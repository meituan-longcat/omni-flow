//! Fixed rank/component fan-in over native events, tied to the existing private
//! request reservation. Neither serialized completion booleans nor seal counts
//! can produce this capability. No separate request registry or worker queue.
use super::*;
use crate::{core::completion::{CompletionSet,Requirement,Stage,Observation,SetState,Ticket},
    memory::{DeviceIpcDescriptor,DeviceWriteView,ProducerOutcome}};
use std::{ffi::c_void,os::unix::net::UnixStream,task::Poll};

#[derive(Clone,Copy,Debug,Eq,PartialEq,Ord,PartialOrd,Hash,serde::Serialize,serde::Deserialize)]
pub struct RankComponent {pub rank:u32,pub component:u32}
#[derive(Clone,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankSelection {pub participant:RankComponent,pub branch:u64,pub indices:Vec<usize>}
struct Member {participant:RankComponent,branch:u64,physical:RankComponent,write:Arc<Mutex<RequestDeviceWrite>>,
    reservation:crate::global_param::request_refs::AllocationBorrow<PreparedAllocation>,indices:Vec<usize>,ticket:Ticket,done:bool}
pub struct RequestRankWrites {allocation_operation:u64,members:Vec<Member>,set:CompletionSet,cancelled:bool,adopted:bool}
pub struct StagedRankPages {
    pub(crate) scope:Arc<RequestScope>,pub(crate) participants:Vec<RankComponent>,
    pub(crate) allocation_operation:u64,
    // Original producer membership, including empty projections. `participants`
    // remains the existing content-publication coverage and must not be
    // repurposed as the allocator's complete source roster.
    pub(crate) allocated_members:Vec<(RankComponent,ReplicaKey)>,
    pub(crate) rows:Vec<(PageIdentity,ReplicaKey,crate::memory::Allocation)>,
    /// Deduplicated prefix pages read by the producer allocation prior to
    /// writing `rows`. Carried so PD handoff protection covers the full
    /// prefix+suffix sequence rather than only newly appended suffix pages
    /// when Prefill gets a multi-turn prefix hit.
    pub(crate) read_prefix_pages:Vec<PageIdentity>,
    pub(crate) row_participants:Vec<RankComponent>,
    /// Optional 0-based logical page index `k` in the sequence for each row in
    /// `rows` (derived from `reservation.reads.len() + writable_index` for
    /// non-striped contiguous producers). Empty when unavailable.
    pub(crate) row_logical_positions:Vec<u32>,
    pub(crate) leases:Vec<Arc<ReplicaLease>>,
    pub(crate) staging:Option<String>,
    pub(crate) selection:Vec<usize>,pub(crate) granted_count:usize,
}
impl Drop for StagedRankPages {
    fn drop(&mut self) {
        let leases=std::mem::take(&mut self.leases);
        if leases.len()>1 {
            if let Some(events)=leases[0].capacity_events() {
                events.batch_notifications(||drop(leases));
                return;
            }
        }
        drop(leases);
    }
}
impl StagedRankPages {
    /// The retained staging nonce is provenance, not mutable readiness. Query
    /// each original replica incarnation after coordinated promotion instead
    /// of creating a second published flag on this producer proof.
    pub(crate) fn validate_published(&self)->Result<()> {
        self.scope.check()?;
        if self.leases.len()!=self.rows.len() {return Err(DataFlowError::Stale("producer publication lease coverage".into()));}
        for lease in &self.leases {lease.validate_published()?;}
        Ok(())
    }
    /// Descriptors for the original physical writer projection. The caller
    /// retains this proof until transfer retirement; discovery must not replace
    /// a member with another ready replica on the same MM.
    pub(crate) fn preload_member_sources(&self, participant:RankComponent)
        ->Result<std::collections::BTreeMap<PageIdentity,Vec<crate::global_param::metadata::redis::PublishedReplica>>> {
        self.scope.check()?;
        if !self.allocated_members.iter().any(|(member,_)|*member==participant) {
            return Err(DataFlowError::Invalid("preload producer participant absent".into()));
        }
        let mut sources=std::collections::BTreeMap::<_,Vec<_>>::new();
        for ((page,replica,allocation),member) in self.rows.iter().zip(&self.row_participants) {
            if *member==participant {
                let descriptor=crate::global_param::metadata::redis::PublishedReplica::from_allocation(replica,allocation)?;
                let rows=sources.entry(page.clone()).or_default();
                if !rows.contains(&descriptor) {rows.push(descriptor);}
            }
        }
        Ok(sources)
    }
    pub(crate) fn validate_preload_projection(&self,proof:&crate::global_param::transfers::PreloadProducer,
        assignment:&crate::global_param::transfers::PreloadSourceAssignment)->Result<()> {
        self.scope.check()?;
        self.validate_published()?;
        if proof.request!=self.scope.request() || proof.allocation_operation!=self.allocation_operation {
            return Err(DataFlowError::Invalid("preload requires original published allocation".into()));
        }
        let (_,replica)=self.allocated_members.iter().find(|(member,_)|*member==proof.participant)
            .ok_or_else(||DataFlowError::Invalid("preload producer participant absent".into()))?;
        let mut pages=assignment.pages.clone();pages.sort_unstable();
        if assignment.source.provider!=replica.location.endpoint || assignment.source.epoch!=replica.location.epoch
            || pages!=self.allocated_member_pages(proof.participant)? {
            return Err(DataFlowError::Invalid("preload projection differs from original producer".into()));
        }
        Ok(())
    }
    /// Original local reservation, meaningful only within this live request
    /// scope. It is neither a publication generation nor remote admission.
    pub fn allocation_operation(&self)->Result<u64> {
        self.scope.check()?;Ok(self.allocation_operation)
    }
    /// Immutable local allocation projection from the original rank writer.
    /// It does not prove that other MMs joined a distributed allocation, nor
    /// that staged rows have become globally published. The caller must retain
    /// this proof and join the original publication fence before dispatch.
    pub fn allocated_members(&self)->Result<&[(RankComponent,ReplicaKey)]> {
        self.scope.check()?;Ok(&self.allocated_members)
    }
    /// Exact selected content for a member, preserving explicit empty members.
    /// No partial-copy progress or additional ownership is recorded here.
    pub fn allocated_member_pages(&self,participant:RankComponent)->Result<Vec<PageIdentity>> {
        self.scope.check()?;
        if !self.allocated_members.iter().any(|(member,_)|*member==participant) {
            return Err(DataFlowError::Invalid("producer member absent from original allocation".into()));
        }
        let mut pages=self.rows.iter().zip(&self.row_participants)
            .filter(|(_,member)|**member==participant).map(|((page,_,_),_)|page.clone()).collect::<Vec<_>>();
        pages.sort_unstable();pages.dedup();Ok(pages)
    }
}
#[path = "completed_ranges.rs"]
mod completed_ranges;
pub use completed_ranges::{CompletedRequestRanges,CompletedRequestRange,CompletedRangeRead};
enum WritePurpose { Bounded, Request, Publication(bool) }
impl PreparedAllocationGroup {
    pub fn prepare_rank_writes(&self,selections:Vec<RankSelection>)->Result<RequestRankWrites> {
        self.prepare_rank_writes_with(selections,WritePurpose::Bounded)
    }
    pub(crate) fn prepare_request_writes(&self,selections:Vec<RankSelection>)->Result<RequestRankWrites> {
        self.prepare_rank_writes_with(selections,WritePurpose::Request)
    }
    pub(crate) fn prepare_publication_fences(&self,selections:Vec<RankSelection>,joined_completion:bool)->Result<RequestRankWrites> {
        self.prepare_rank_writes_with(selections,WritePurpose::Publication(joined_completion))
    }
    fn prepare_rank_writes_with(&self,selections:Vec<RankSelection>,mode:WritePurpose)->Result<RequestRankWrites> {
        self.scope.check()?;
        if selections.is_empty() || selections.len()>crate::types::MAX_MODEL_COMPONENTS {return Err(DataFlowError::Invalid("rank coverage count".into()));}
        let mut coverage:HashMap<u64,HashSet<usize>>=HashMap::with_capacity(selections.len());
        for selection in &selections {
            let branch=self.branches.iter().find(|(id,_)|*id==selection.branch)
                .ok_or_else(||DataFlowError::Invalid("unknown rank branch".into()))?;
            if selection.indices.is_empty() {continue;}
            let selected=coverage.entry(selection.branch).or_insert_with(||HashSet::with_capacity(selection.indices.len()));
            for index in &selection.indices {
                if *index>=branch.1.range.len() || !selected.insert(*index) {
                    return Err(DataFlowError::Invalid("overlapping/out-of-range producer coverage".into()));
                }
            }
        }
        if coverage.is_empty() {return Err(DataFlowError::Invalid("producer has no selected slots".into()));}
        if self.aligned {
            // Same-slot model groups are one physical publication unit. Grant
            // only a complete component quorum, before exposing any native
            // mapping or taking write pins. Multiple ranks may partition a
            // component, but every component must cover the same selected slots.
            let groups=&self.owner_groups;
            if groups.iter().any(|group| {
                let expected=group.iter().find_map(|branch|coverage.get(branch));
                expected.is_some_and(|slots|group.iter().any(|branch|coverage.get(branch)!=Some(slots)))
            }) {
                return Err(DataFlowError::Invalid("aligned producer requires complete same-slot component coverage".into()));
            }
        }
        let requirements:Vec<_>=selections.iter().map(|s|Requirement {rank:Some(s.participant.rank),component:s.participant.component,stage:Stage::Producer,part:0}).collect();
        let mut set=CompletionSet::new(&requirements).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
        let tickets:Vec<_>=set.tickets().collect();
        let mut members:Vec<Member>=Vec::new();
        for (selection,ticket) in selections.into_iter().zip(&tickets) {
            let branch=&self.branches.iter().find(|(id,_)|*id==selection.branch).unwrap().1;
            if selection.indices.is_empty() {
                // An empty-slice participant (e.g. a PageStripe rank owning 0
                // pages in a short subrange) still participates in the fence
                // roster so workers have a uniform capability contract, but
                // retains no slot allocations.
                let mut physical = selection.participant;
                let mut shared = None;
                if matches!(mode, WritePurpose::Request | WritePurpose::Publication(true)) {
                    for previous in members.iter().filter(|m| m.participant.rank == selection.participant.rank) {
                        let same_target = match (&branch.target.location.storage, &previous.reservation.target.location.storage) {
                            (crate::memory::StorageMedium::Device { device: a }, crate::memory::StorageMedium::Device { device: b }) => a == b,
                            (crate::memory::StorageMedium::Host { .. }, crate::memory::StorageMedium::Host { .. }) => matches!(mode, WritePurpose::Request),
                            _ => false,
                        };
                        if same_target {
                            let prior = previous.write.lock();
                            if let super::device_write::NativeWrite::Device(prior_dev) = &prior.native {
                                prior_dev.mark_completion_event_shared()?;
                            }
                            physical = previous.physical;
                            shared = Some(previous.write.clone());
                            break;
                        }
                    }
                }
                let write = match shared {
                    Some(shared) => shared,
                    None => {
                        let mut write = branch.prepare_empty_fence()?;
                        for previous in members.iter().filter(|m| m.participant.rank == selection.participant.rank) {
                            let prior = previous.write.lock();
                            let compatible = match (&mut write.native, &prior.native) {
                                (super::device_write::NativeWrite::Device(current), super::device_write::NativeWrite::Device(prior)) => current.share_completion_event(prior)?,
                                _ => false,
                            };
                            if compatible { break; }
                        }
                        write.native.retain_completed_pins();
                        Arc::new(Mutex::new(write))
                    }
                };
                let reservation = branch.clone();
                members.push(Member { participant: selection.participant, branch: selection.branch, physical, write, reservation, indices: selection.indices, ticket: *ticket, done: false });
                continue;
            }
            let mut physical=selection.participant;
            let mut shared=None;
            // Completion-only request or explicitly joined publication fences
            // carry no views. Their rank/device uses one terminal stream and
            // process lifetime; independent publication channels stay separate.
            // Keep logical component coverage intact for publication checks,
            // but expose only one physical completion channel for that group.
            if matches!(mode,WritePurpose::Request|WritePurpose::Publication(true)) {
                for previous in members.iter().filter(|m|m.participant.rank==selection.participant.rank) {
                    let same_target=match (&branch.target.location.storage,&previous.reservation.target.location.storage) {
                        (crate::memory::StorageMedium::Device {device:a},crate::memory::StorageMedium::Device {device:b})=>a==b,
                        (crate::memory::StorageMedium::Host {..},crate::memory::StorageMedium::Host {..})=>matches!(mode,WritePurpose::Request),
                        _=>false,
                    };
                    if same_target {
                        let retention=branch.retain_request_fence_range(&selection.indices)?;
                        let mut prior=previous.write.lock();
                        if let super::device_write::NativeWrite::Device(prior_dev)=&prior.native {
                            prior_dev.mark_completion_event_shared()?;
                        }
                        prior.retention.push(retention);
                        prior.held.push(branch.clone());
                        physical=previous.physical;shared=Some(previous.write.clone());
                        break;
                    }
                }
            }
            let write=match shared {
                Some(shared)=>shared,
                None=>{
                    let mut write=match mode {
                        WritePurpose::Bounded=>branch.prepare_native_write(&selection.indices)?,
                        WritePurpose::Request|WritePurpose::Publication(_)=>branch.prepare_request_fence(&selection.indices)?,
                    };
                    for previous in members.iter().filter(|m|m.participant.rank==selection.participant.rank) {
                        let prior=previous.write.lock();
                        let compatible=match (&mut write.native,&prior.native) {
                            (super::device_write::NativeWrite::Device(current),super::device_write::NativeWrite::Device(prior))=>current.share_completion_event(prior)?,
                            _=>false,
                        };
                        if compatible {break;}
                    }
                    write.native.retain_completed_pins();Arc::new(Mutex::new(write))
                },
            };
            let reservation=branch.clone();
            members.push(Member {participant:selection.participant,branch:selection.branch,physical,write,reservation,indices:selection.indices,ticket:*ticket,done:false});
        }
        set.start_batch(&tickets).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
        Ok(RequestRankWrites {allocation_operation:self.operation,members,set,cancelled:false,adopted:false})
    }
}
impl RequestRankWrites {
    pub(crate) fn physical_participants(&self)->Vec<RankComponent> {
        self.members.iter().filter(|member|member.participant==member.physical).map(|member|member.participant).collect()
    }
    pub(crate) fn check_scope(&self, scope: &Arc<RequestScope>) -> Result<()> {
        scope.check()?;
        if self.adopted || self.members.iter().any(|member|
            !Arc::ptr_eq(&member.reservation.scope, scope)) {
            return Err(DataFlowError::Stale("rank producer request scope".into()));
        }
        Ok(())
    }
    fn member(&mut self,participant:RankComponent)->Result<&mut Member> {
        if self.adopted {return Err(DataFlowError::Stale("rank set already adopted".into()));}
        self.members.iter_mut().find(|m|m.participant==participant && m.physical==participant).ok_or_else(||DataFlowError::Invalid("unregistered rank/component".into()))
    }
    pub fn export_ipc(&mut self,participant:RankComponent,channel:UnixStream)->Result<DeviceIpcDescriptor> {self.member(participant)?.write.lock().export_ipc(channel)}
    pub fn export_host(&mut self,participant:RankComponent,channel:UnixStream)->Result<crate::memory::HostIpcDescriptor> {self.member(participant)?.write.lock().export_host(channel)}
    /// # Safety
    /// Same producer stream/pointer obligations as RequestDeviceWrite::views.
    pub unsafe fn views(&mut self,participant:RankComponent)->Result<&[DeviceWriteView]> {
        let member=self.member(participant)?;
        // Bounded writers retain unique native grants. Grouped request
        // writers only expose a completion fence, never tensor pointers.
        let write=Arc::get_mut(&mut member.write).ok_or_else(||DataFlowError::Invalid("grouped request writer has no per-component views".into()))?;
        write.get_mut().views()
    }
    /// # Safety
    /// Stream covers all accesses for this exact rank/component batch.
    pub unsafe fn record_completion(&mut self,participant:RankComponent,stream:*mut c_void)->Result<()> {self.member(participant)?.write.lock().record_completion(stream)}
    pub(crate) fn mark_quarantined(&self) {
        // Fan-in retains every original member until the complete physical
        // outcome is known. Joined views charge each underlying owner once.
        for member in &self.members {member.reservation.writes.mark_quarantined();}
    }
    pub fn cancel(&mut self) {self.cancelled=true;for member in &mut self.members {member.write.lock().cancel();}}
    pub fn poll(&mut self)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        // Drain all ranks even after one becomes unknown; a failed rank does
        // not permit abandonment of an unrelated healthy rank's event.
        for member in &mut self.members {
            if member.done {continue;}
            let observation=match member.write.lock().poll_with(cx) {
                Poll::Pending=>continue,
                Poll::Ready(ProducerOutcome::Complete)=>Observation::Complete,
                Poll::Ready(ProducerOutcome::Cancelled)=>{self.cancelled=true;Observation::FailedSafe},
                Poll::Ready(ProducerOutcome::Unknown(_))=>Observation::Unknown,
            };
            self.set.observe(member.ticket,observation).expect("fixed native coverage");member.done=true;
        }
        if self.members.iter().any(|m|!m.done) {return Poll::Pending;}
        Poll::Ready(match self.set.state() {
            SetState::Quarantined=>ProducerOutcome::Unknown("rank producer completion unknown".into()),
            _ if self.cancelled=>ProducerOutcome::Cancelled,
            SetState::Complete=>ProducerOutcome::Complete,
            _=>ProducerOutcome::Cancelled,
        })
    }
    /// One identity per selected slot, in registration/selection order. Actual
    /// ownership moves without tensor copies; ready rows are content staging,
    /// not yet a session manifest commit.
    pub async fn stage(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>)->Result<StagedRankPages> {
        self.stage_with_nonce(store,pages,None,None,None,None,||Ok(()),None).await
    }
    pub async fn stage_owned(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>)->Result<StagedRankPages> {
        self.stage_gated(store,pages,None,true,||Ok(())).await
    }
    pub async fn stage_subset(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>,indices:&[usize],owned:bool)->Result<StagedRankPages> {
        self.stage_gated(store,pages,Some(indices),owned,||Ok(())).await
    }
    pub(crate) async fn stage_gated(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>,selection:Option<&[usize]>,owned:bool,gate:impl FnOnce()->Result<()>)->Result<StagedRankPages> {
        self.stage_gated_with_diagnostics(store,pages,selection,owned,gate,None).await
    }
    pub(crate) async fn stage_gated_with_diagnostics(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>,selection:Option<&[usize]>,owned:bool,gate:impl FnOnce()->Result<()>,diagnostic:Option<crate::diagnostics::Identity>)->Result<StagedRankPages> {
        let nonce=if owned && !store.independent_publication() && !pages.is_empty() {
            let mut nonce=[0u8;16];
            getrandom::fill(&mut nonce).map_err(|error|DataFlowError::Transfer(format!("staging nonce entropy failed: {error}")))?;
            const HEX:&[u8;16]=b"0123456789abcdef";
            let mut encoded=String::with_capacity(32);
            for b in nonce {encoded.push(HEX[(b>>4) as usize] as char);encoded.push(HEX[(b&0x0f) as usize] as char);}
            Some(encoded)
        } else {None};
        self.stage_with_nonce(store,pages,nonce,selection,None,None,gate,diagnostic).await
    }
    pub(crate) async fn stage_with_tokens_gated_with_diagnostics(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>,selection:Option<&[usize]>,staged:bool,actual_end_tokens:Option<u64>,gate:impl FnOnce()->Result<()>,diagnostic:Option<crate::diagnostics::Identity>)->Result<StagedRankPages> {
        let nonce=if staged {
            let mut nonce=[0u8;16];
            getrandom::fill(&mut nonce).map_err(|error|DataFlowError::Transfer(format!("staging nonce entropy failed: {error}")))?;
            const HEX:&[u8;16]=b"0123456789abcdef";
            let mut encoded=String::with_capacity(32);
            for b in nonce {encoded.push(HEX[(b>>4) as usize] as char);encoded.push(HEX[(b&0x0f) as usize] as char);}
            Some(encoded)
        } else {None};
        self.stage_with_nonce(store,pages,nonce,selection,None,actual_end_tokens,gate,diagnostic).await
    }
    pub(crate) async fn stage_with_local_pages_gated_with_diagnostics(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>,selection:Option<&[usize]>,local_only_pages:&HashSet<u64>,gate:impl FnOnce()->Result<()>,diagnostic:Option<crate::diagnostics::Identity>)->Result<StagedRankPages> {
        self.stage_with_nonce(store,pages,None,selection,Some(local_only_pages),None,gate,diagnostic).await
    }
    pub(crate) async fn stage_with_local_pages_and_tokens_gated_with_diagnostics(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>,selection:Option<&[usize]>,local_only_pages:&HashSet<u64>,actual_end_tokens:Option<u64>,gate:impl FnOnce()->Result<()>,diagnostic:Option<crate::diagnostics::Identity>)->Result<StagedRankPages> {
        self.stage_with_nonce(store,pages,None,selection,Some(local_only_pages),actual_end_tokens,gate,diagnostic).await
    }
    #[allow(clippy::too_many_arguments)]
    async fn stage_with_nonce(&mut self,store:&Arc<ReplicaStore>,pages:Vec<PageIdentity>,staging:Option<String>,selection:Option<&[usize]>,local_only_pages:Option<&HashSet<u64>>,actual_end_tokens:Option<u64>,gate:impl FnOnce()->Result<()>,diagnostic:Option<crate::diagnostics::Identity>)->Result<StagedRankPages> {
        if self.adopted || self.poll()!=Poll::Ready(ProducerOutcome::Complete) {
            return Err(DataFlowError::Busy("complete uncancelled rank coverage required".into()));
        }
        let scope=self.members[0].reservation.scope.clone();scope.check()?;
        if !pages.is_empty() {
            for member in &self.members {member.reservation.writes.check_publishable()?;}
        }
        let total=self.members.iter().map(|m|m.indices.len()).sum::<usize>();
        if selection.is_some_and(|indices|indices.len()!=pages.len() || indices.windows(2).any(|w|w[0]>=w[1]) || indices.last().is_some_and(|i|*i>=total)) {
            return Err(DataFlowError::Invalid("producer subset selection".into()));
        }
        let mut rows=Vec::with_capacity(pages.len());let mut row_participants=Vec::with_capacity(pages.len());
        let mut row_logical_positions=Vec::with_capacity(pages.len());
        let mut adopted_indices=Vec::with_capacity(self.members.len());
        let mut global_index=0usize;
        let mut sel_cursor=0usize;
        let mut identities=pages.into_iter();
        for member in &self.members {
            let reservation=&member.reservation;
            let mut adopting=Vec::with_capacity(member.indices.len());
            let allocations=reservation.allocations()?;
            let read_len = reservation.read_count();
            for index in &member.indices {
                let is_selected=match selection {
                    None=>true,
                    Some(indices)=>{
                        if indices.get(sel_cursor)==Some(&global_index) {sel_cursor+=1;true} else {false}
                    }
                };
                global_index+=1;
                if !is_selected {continue;}
                let page=identities.next().ok_or_else(||DataFlowError::Invalid("missing produced page identity".into()))?;
                rows.push((page,reservation.target.clone(),allocations[*index].clone()));
                row_participants.push(member.participant);adopting.push(reservation.range.start+index);
                row_logical_positions.push((read_len + *index) as u32);
            }
            adopted_indices.push(adopting);
        }
        if identities.next().is_some() {return Err(DataFlowError::Invalid("extra produced page identity".into()));}
        if self.members.iter().any(|m|!m.reservation.writes.uses_store(store)) {
            return Err(DataFlowError::Invalid("rank handoff uses another physical store".into()));
        }
        let writes=self.members.iter().map(|member|member.reservation.writes.clone()).collect::<Vec<_>>();
        let adopted=&mut self.adopted;
        let mut transfer=|new_rows:&[usize]| {
            let mut new_cursor=0usize;
            let mut row_index=0;
            for (writes,indices) in writes.iter().zip(&adopted_indices) {
                let adopting:Vec<_>=indices.iter().copied().filter(|_| {
                    let newly_adopted=new_rows.get(new_cursor)==Some(&row_index);
                    if newly_adopted {new_cursor+=1;}
                    row_index+=1;newly_adopted
                }).collect();
                writes.adopt(&adopting);
            }
            *adopted=true;
        };
        let use_macro_adoption = staging.is_none()
            && rows
                .iter()
                .any(|(page, _, _)| store.effective_macro_pages_for(page) > 1);
        if !use_macro_adoption && staging.is_none() && !rows.is_empty() {
            let mut anchors_by_stripe: std::collections::BTreeMap<(u32, u32), &Member> =
                std::collections::BTreeMap::new();
            for member in &self.members {
                if member.indices.is_empty() {
                    continue;
                }
                let stripe = store.registered_target_page_stripe(&member.reservation.target);
                anchors_by_stripe
                    .entry((stripe.stride, stripe.first))
                    .and_modify(|existing| {
                        if member.branch < existing.branch {
                            *existing = member;
                        }
                    })
                    .or_insert(member);
            }
            let sample = &rows[0].0;
            let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                sample.parameter.clone(),
                sample.revision.clone(),
                sample.schema.clone(),
            );
            let record_member = |anchor: &Member| -> Vec<u64> {
                let mut writes: Vec<(u32, u64)> = rows
                    .iter()
                    .zip(&row_participants)
                    .zip(&row_logical_positions)
                    .filter(|((_, &part), _)| part == anchor.participant)
                    .map(|(((page, _, _), _), &pos)| (pos, page.page_id))
                    .collect();
                writes.sort_unstable_by_key(|&(pos, _)| pos);
                anchor.reservation.record_staged_write_sequence(&writes)
            };
            if let Some(&anchor) = anchors_by_stripe.get(&(1, 0)) {
                let seq = record_member(anchor);
                store.prefix_topology().register_sequence(&ns, &seq);
            } else if let Some((&(stride, _), _)) = anchors_by_stripe.iter().next() {
                let stride_usize = stride as usize;
                let same_stride: Vec<(usize, &Member)> = anchors_by_stripe
                    .iter()
                    .filter_map(|(&(s, f), &m)| (s == stride).then_some((f as usize, m)))
                    .collect();
                if stride_usize > 1 && same_stride.len() == stride_usize {
                    let mut global_seq: Vec<Option<u64>> = Vec::new();
                    for (first, member) in same_stride {
                        for (local_idx, pid) in record_member(member).into_iter().enumerate() {
                            let gpos = local_idx * stride_usize + first;
                            if gpos >= global_seq.len() {
                                global_seq.resize(gpos + 1, None);
                            }
                            global_seq[gpos] = Some(pid);
                        }
                    }
                    let contiguous: Vec<u64> =
                        global_seq.into_iter().take_while(Option::is_some).flatten().collect();
                    store.prefix_topology().register_sequence(&ns, &contiguous);
                } else if let Some(&(_, anchor)) = same_stride.first() {
                    let seq = record_member(anchor);
                    store.prefix_topology().register_strided_hint_sequence(&ns, &seq);
                }
            }
        }
        let leases = if rows.is_empty() {
            gate()?;
            transfer(&[]);
            vec![]
        } else if use_macro_adoption {
            let fine_page_tokens = rows
                .iter()
                .find_map(|(page, _, _)| store.registered_component_page_tokens(page).filter(|&ps| ps > 0));
            // Pick a deterministic token-page anchor member and accumulate its
            // staged `(logical_pos, page_id)` pairs on the shared
            // `PreparedAllocation` so macro blocks spanning multiple turns
            // (`read_prefix + writes`) or multiple `chunked_prefill_size`
            // batches (`chunk1 + chunk2 >= K`) assemble and publish cleanly
            // while sub-macro prompts stay local.
            let macro_participants: HashSet<RankComponent> = rows
                .iter()
                .zip(&row_participants)
                .filter(|((page, _, _), _)| store.effective_macro_pages_for(page) > 1)
                .map(|(_, &part)| part)
                .collect();
            let mut anchors_by_stripe: std::collections::BTreeMap<(u32, u32), &Member> =
                std::collections::BTreeMap::new();
            let mut anchors_by_endpoint_stripe: std::collections::BTreeMap<(&str, u32, u32), &Member> =
                std::collections::BTreeMap::new();
            for member in &self.members {
                if member.indices.is_empty() || !macro_participants.contains(&member.participant) {
                    continue;
                }
                let stripe = store.registered_target_page_stripe(&member.reservation.target);
                let key = (stripe.stride, stripe.first);
                anchors_by_stripe
                    .entry(key)
                    .and_modify(|existing| {
                        if member.branch < existing.branch {
                            *existing = member;
                        }
                    })
                    .or_insert(member);
                let ep_key = (
                    member.reservation.target.location.endpoint.as_str(),
                    stripe.stride,
                    stripe.first,
                );
                anchors_by_endpoint_stripe
                    .entry(ep_key)
                    .and_modify(|existing| {
                        if member.branch < existing.branch {
                            *existing = member;
                        }
                    })
                    .or_insert(member);
            }
            let record_for = |anchor: &Member| -> Vec<u64> {
                let anchor_part = anchor.participant;
                let mut anchor_writes: Vec<(u32, u64)> = rows
                    .iter()
                    .zip(&row_participants)
                    .zip(&row_logical_positions)
                    .filter(|((_, &part), _)| part == anchor_part)
                    .map(|(((page, _, _), _), &pos)| (pos, page.page_id))
                    .collect();
                anchor_writes.sort_unstable_by_key(|&(pos, _)| pos);
                anchor.reservation.record_staged_write_sequence(&anchor_writes)
            };
            let base_macro_pages = store.macro_page_policy().effective_pages(fine_page_tokens);
            let mut assembled_sibling_pages: Vec<(PageIdentity, ReplicaKey)> = Vec::new();
            let non_striped_seq: Option<Vec<u64>> = anchors_by_stripe
                .get(&(1, 0))
                .map(|&anchor| record_for(anchor));
            let striped_stride: Option<u32> = anchors_by_stripe
                .keys()
                .find_map(|&(stride, _)| (stride > 1).then_some(stride));
            let prefer_striped = striped_stride.is_some_and(|stride| {
                let same_count = anchors_by_stripe.keys().filter(|&&(s, _)| s == stride).count();
                let non_striped_len = non_striped_seq.as_ref().map_or(0, Vec::len);
                non_striped_len == 0
                    || (same_count == stride as usize
                        && anchors_by_stripe
                            .iter()
                            .filter(|(&(s, _), _)| s == stride)
                            .map(|(_, &m)| record_for(m).len())
                            .sum::<usize>()
                            > non_striped_len)
            });
            let macro_plan: Option<(Vec<u64>, Option<usize>, bool)> =
                if !prefer_striped && non_striped_seq.is_some() {
                    Some((non_striped_seq.unwrap(), None, true))
                } else if let Some(stride) = striped_stride {
                    let stride_usize = stride as usize;
                    let same_stride: Vec<(u32, &Member)> = anchors_by_stripe
                        .iter()
                        .filter_map(|(&(s, f), &m)| (s == stride).then_some((f, m)))
                        .collect();
                    if stride_usize > 1 && same_stride.len() == stride_usize {
                        // Prefer a single endpoint that locally owns a complete
                        // set of `stride` stripes (e.g. multi-node redundant
                        // KVP replicas such as 2-node QCP16+KVP8 where each
                        // node independently holds all 8 stripes).
                        let complete_local_endpoint: Option<Vec<(u32, &Member)>> = {
                            let mut by_ep: std::collections::BTreeMap<&str, Vec<(u32, &Member)>> =
                                std::collections::BTreeMap::new();
                            for (&(ep, s, f), &m) in &anchors_by_endpoint_stripe {
                                if s == stride {
                                    by_ep.entry(ep).or_default().push((f, m));
                                }
                            }
                            by_ep
                                .into_values()
                                .find(|stripes| stripes.len() == stride_usize)
                        };
                        let (chosen_stripes, single_endpoint_complete) =
                            if let Some(local_stripes) = complete_local_endpoint {
                                (local_stripes, true)
                            } else {
                                let distinct_endpoints: HashSet<&str> = same_stride
                                    .iter()
                                    .map(|(_, m)| m.reservation.target.location.endpoint.as_str())
                                    .collect();
                                (same_stride, distinct_endpoints.len() <= 1)
                            };
                        // All cyclic DCP/KVP stripes are staged in the same batch:
                        // interleave into the contiguous global logical page sequence.
                        let stripe_seqs: Vec<(usize, Vec<u64>)> = chosen_stripes
                            .into_iter()
                            .map(|(first, m)| (first as usize, record_for(m)))
                            .collect();
                        let mut global_seq: Vec<Option<u64>> = Vec::new();
                        for (first, seq) in stripe_seqs {
                            for (local_idx, pid) in seq.into_iter().enumerate() {
                                let gpos = local_idx * stride_usize + first;
                                if gpos >= global_seq.len() {
                                    global_seq.resize(gpos + 1, None);
                                }
                                global_seq[gpos] = Some(pid);
                            }
                        }
                        let contiguous: Vec<u64> = global_seq
                            .into_iter()
                            .take_while(Option::is_some)
                            .flatten()
                            .collect();
                        if !single_endpoint_complete {
                            // Multi-node DCP stripes live on distinct endpoints: a single
                            // boundary endpoint cannot export peer nodes' stripes via
                            // dynamic local slot lookup. Register the exact global sequence
                            // in `PrefixTopology` and fall back to fine-page publication
                            // so remote consumers address each node's stripes directly.
                            if !contiguous.is_empty() {
                                let sample = &rows[0].0;
                                let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                                    sample.parameter.clone(),
                                    sample.revision.clone(),
                                    sample.schema.clone(),
                                );
                                store.prefix_topology().register_sequence(&ns, &contiguous);
                            }
                            None
                        } else {
                            Some((contiguous, None, true))
                        }
                    } else if stride_usize > 1 && !same_stride.is_empty() {
                        let sample = &rows[0].0;
                        let prefix_ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                            sample.parameter.clone(),
                            sample.revision.clone(),
                            sample.schema.clone(),
                        );
                        let all_complete_local = same_stride
                            .iter()
                            .all(|(_, m)| store.has_complete_local_stripes_for(&m.reservation.target));
                        if !all_complete_local || base_macro_pages % stride_usize != 0 {
                            // Multi-node split-DCP (this MM owns only a strict subset of
                            // `0..stride`) or non-divisible macro span: fall back to
                            // fine-page publication so remote consumers address every
                            // node's stripes directly without unserveable macro holes.
                            for &(_, m) in &same_stride {
                                let seq = record_for(m);
                                if !seq.is_empty() {
                                    store.prefix_topology().register_strided_hint_sequence(&prefix_ns, &seq);
                                }
                            }
                            None
                        } else {
                            // Single-node complete-stripe MM with per-rank/subset staging:
                            // assemble all `stride` local stripes under the SAME global
                            // boundary `macro_page_id` before mounting/publishing so no
                            // split macro IDs or unlinked sibling evictions can occur.
                            let macro_ns = crate::global_param::replicas::macro_page::MacroNamespace::from_page(sample);
                            let correlation = scope
                                .session_id()
                                .map(str::to_owned)
                                .unwrap_or_else(|| {
                                    format!(
                                        "owner:{}:{}:req:{}",
                                        scope.owner().epoch,
                                        scope.owner().id,
                                        scope.request()
                                    )
                                });
                            let mut assembled_result = None;
                            let current_stripes: HashSet<u32> =
                                same_stride.iter().map(|&(f, _)| f).collect();
                            for &(first, m) in &same_stride {
                                let seq = record_for(m);
                                if seq.is_empty() {
                                    continue;
                                }
                                store.prefix_topology().register_strided_hint_sequence(&prefix_ns, &seq);
                                let anchor_comp = rows
                                    .iter()
                                    .zip(&row_participants)
                                    .find(|(_, &part)| part == m.participant)
                                    .map(|((page, _, _), _)| page.component.clone())
                                    .unwrap_or_else(|| sample.component.clone());
                                let stripe_spec = crate::service::models::PageStripe {
                                    stride,
                                    first,
                                };
                                if let Some(done) = store
                                    .macro_directory()
                                    .record_and_try_assemble_local_stripe(
                                        &macro_ns,
                                        &correlation,
                                        anchor_comp,
                                        m.reservation.target.clone(),
                                        stripe_spec,
                                        seq,
                                    )
                                {
                                    assembled_result = Some(done);
                                }
                            }
                            if let Some((contiguous, assembled_stripes)) = assembled_result {
                                for item in assembled_stripes {
                                    if current_stripes.contains(&item.first) {
                                        continue;
                                    }
                                    if let Some(&last_pid) = item.sequence.last() {
                                        assembled_sibling_pages.push((
                                            PageIdentity {
                                                parameter: sample.parameter.clone(),
                                                revision: sample.revision.clone(),
                                                schema: sample.schema.clone(),
                                                component: item.anchor_component,
                                                page_id: last_pid,
                                            },
                                            item.anchor_key,
                                        ));
                                    }
                                }
                                Some((contiguous, None, true))
                            } else {
                                // Wait for sibling local stripes on this MM to finish
                                // staging before mounting/publishing the unified block.
                                Some((Vec::new(), None, false))
                            }
                        }
                    } else {
                        Some((Vec::new(), None, false))
                    }
                } else if let Some(anchor) = self.members.iter().min_by_key(|m| m.branch) {
                    Some((record_for(anchor), None, true))
                } else {
                    Some((Vec::new(), None, true))
                };
            if let Some((full_seq_ids, macro_pages_override, dp_master_publish)) = macro_plan {
                let adopted_leases = store
                    .adopt_completed_macro_striped_with_tokens_gated_with_diagnostics(
                        &rows,
                        &full_seq_ids,
                        local_only_pages,
                        fine_page_tokens,
                        actual_end_tokens,
                        macro_pages_override,
                        dp_master_publish,
                        gate,
                        transfer,
                        diagnostic,
                    )
                    .await?;
                if !assembled_sibling_pages.is_empty() {
                    store
                        .try_mirror_mount_and_publish_for_pages(&assembled_sibling_pages)
                        .await;
                }
                adopted_leases
            } else if let Some(local_pages) = local_only_pages {
                store
                    .adopt_completed_with_local_pages_gated_with_diagnostics(
                        &rows,
                        local_pages,
                        gate,
                        transfer,
                        diagnostic,
                    )
                    .await?
            } else {
                store
                    .adopt_completed_dedup_gated_with_diagnostics(&rows, gate, transfer, diagnostic)
                    .await?
            }
        } else if let Some(nonce) = &staging {
            store
                .adopt_staged_dedup_gated_with_diagnostics(
                    &rows,
                    nonce,
                    Arc::downgrade(&scope),
                    gate,
                    transfer,
                    diagnostic,
                )
                .await?
        } else if let Some(local_pages) = local_only_pages {
            store
                .adopt_completed_with_local_pages_gated_with_diagnostics(
                    &rows,
                    local_pages,
                    gate,
                    transfer,
                    diagnostic,
                )
                .await?
        } else {
            store
                .adopt_completed_dedup_gated_with_diagnostics(&rows, gate, transfer, diagnostic)
                .await?
        };
        // A completed duplicate producer still proves the content, but the
        // immutable cache owns the earlier physical copy. Publish that exact
        // allocation; leave the redundant private allocation request-owned.
        for (row,lease) in rows.iter_mut().zip(&leases) {row.2=lease.allocation().clone();}
        let mut read_prefix_pages = Vec::new();
        for member in &self.members {
            let read_len = member.reservation.read_count();
            for ridx in 0..read_len {
                if let Some(identity) = member.reservation.read_identity(ridx) {
                    read_prefix_pages.push(identity.clone());
                }
            }
        }
        read_prefix_pages.sort_unstable();
        read_prefix_pages.dedup();
        for member in &mut self.members {member.write.lock().native.release_completed_pins();}
        Ok(StagedRankPages {scope,participants:self.members.iter().zip(&adopted_indices).filter(|(_,indices)|!indices.is_empty()).map(|(m,_)|m.participant).collect(),
            allocation_operation:self.allocation_operation,
            allocated_members:self.members.iter().map(|member|(member.participant,member.reservation.target.clone())).collect(),
            read_prefix_pages,row_participants,row_logical_positions,rows,leases:leases.into_iter().map(Arc::new).collect(),staging,
            selection:selection.map_or_else(||(0..total).collect(),|indices|indices.to_vec()),granted_count:total})
    }
}
