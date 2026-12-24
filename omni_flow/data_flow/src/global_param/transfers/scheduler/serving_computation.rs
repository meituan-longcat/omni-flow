//! Storage-free model work uses the original request job and native fence.
use super::*;
use crate::memory::ProducerOutcome;
use std::task::Poll;

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComputationPlan {pub binding:ServingBorrow,pub phases:u32}
#[derive(Clone,Copy,PartialEq,Eq)]
enum Phase {Unclaimed,Claimed,Complete,Cancelled}
struct Participant {owner:OwnerToken,closed:Arc<AtomicBool>,phases:Vec<Phase>}
struct ComputationState {participants:BTreeMap<u32,Participant>,cancelled:bool,unknown:Option<String>}
pub(crate) struct ComputationFence {state:Mutex<ComputationState>}
pub(crate) struct ComputationWork {pub events:Arc<native_fence::NativeFence>,fence:Arc<ComputationFence>,plan:ComputationPlan}
impl ComputationWork {
    pub fn worker_closed(&self,owner:OwnerToken)->bool {self.fence.state.lock().participants.values().any(|p|p.owner==owner)}
}
impl ComputationFence {
    pub fn poll(&self,cancelled:bool)->Poll<ProducerOutcome> {
        let mut state=self.state.lock();state.cancelled|=cancelled;
        let cancelled=state.cancelled;
        for participant in state.participants.values_mut() {
            if cancelled || participant.closed.load(Ordering::Acquire) {
                for phase in &mut participant.phases {if *phase==Phase::Unclaimed {*phase=Phase::Cancelled;}}
            }
        }
        if state.participants.values().any(|p|p.closed.load(Ordering::Acquire)&&p.phases.contains(&Phase::Claimed)) {
            return Poll::Ready(ProducerOutcome::Unknown("serving worker disappeared with claimed computation".into()));
        }
        if let Some(reason)=&state.unknown {return Poll::Ready(ProducerOutcome::Unknown(reason.clone()));}
        if state.participants.values().any(|p|p.phases.iter().any(|v|matches!(v,Phase::Unclaimed|Phase::Claimed))) {return Poll::Pending;}
        if cancelled || state.participants.values().any(|p|p.phases.contains(&Phase::Cancelled)) {Poll::Ready(ProducerOutcome::Cancelled)} else {Poll::Ready(ProducerOutcome::Complete)}
    }
}
impl PhysicalTransfers {
    pub fn submit_serving_computation(&self,owner:OwnerToken,request:u64,operation:u64,plan:ComputationPlan)->Result<Vec<OperationReport>> {
        if !(1..=16).contains(&plan.phases) {return Err(DataFlowError::Invalid("serving computation phase bound".into()));}
        let workers={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let binding=serving_revision::serving(&state,owner,plan.binding.serving_request)?;
            if binding.workers.len()!=binding.declaration.participants.len() {return Err(DataFlowError::Invalid("computation requires every serving worker binding".into()));}
            binding.workers.iter().map(|(id,worker)| {
                self.check_owner(&state,*worker)?;
                Ok((*id,Participant {owner:*worker,closed:state.owners[&worker.id].closed.clone(),phases:vec![Phase::Unclaimed;plan.phases as usize]}))
            }).collect::<Result<BTreeMap<_,_>>>()?
        };
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        self.admit_serving_operation(owner,request,operation,plan.binding)?;
        let borrow=plan.binding;
        let result=self.submit_request_work(owner,request,"serving_computation_v1",vec![(operation,plan.clone())],move |_| {
            let fence=Arc::new(ComputationFence {state:Mutex::new(ComputationState {participants:workers,cancelled:false,unknown:None})});
            let events=native_fence::NativeFence::computation(scope,fence.clone());
            Ok(vec![Pending {plan:WorkPlan::Computation(Arc::new(ComputationWork {events,fence,plan})),bytes:0,waiting_for:None,after:vec![],frontier:vec![]}])
        });
        if result.is_err() {let _=self.abort_unsubmitted_serving_operation(owner,request,operation,borrow);}
        result
    }
    pub fn cancel_serving_computation(&self,owner:OwnerToken,request:u64,operation:u64)->Result<()> {
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let id=requests::operation_job(&state,owner,request,operation)?;
        let job=state.jobs.get_mut(&id).unwrap();
        if !job.computation {return Err(DataFlowError::Invalid("not a serving computation".into()));}
        if job.releasable() {return Ok(());}
        job.cancel();drop(state);self.shared.events.notify();Ok(())
    }
    pub fn serving_computation_phase(&self,worker:OwnerToken,owner:OwnerToken,request:u64,operation:u64,participant:u32,phase:u32,complete:bool,unknown:Option<String>)->Result<Value> {
        if unknown.as_ref().is_some_and(|reason|reason.len()>4096) {return Err(DataFlowError::Invalid("computation failure bounds".into()));}
        let state=self.shared.state.lock();self.check_owner(&state,worker)?;
        if !complete {self.check_owner(&state,owner)?;}
        if owner.epoch!=self.epoch {return Err(DataFlowError::Stale("computation owner epoch".into()));}
        let id=requests::operation_job(&state,owner,request,operation)?;
        let job=&state.jobs[&id];
        let work=match job.pending.as_ref().map(|p|&p.plan) {
            Some(WorkPlan::Computation(work))=>work.clone(),
            _=>return Err(DataFlowError::Stale("serving computation is not live".into())),
        };
        if phase>=work.plan.phases {return Err(DataFlowError::Invalid("computation phase out of range".into()));}
        let mut compute=work.fence.state.lock();
        if !complete && (job.cancelled() || compute.cancelled) {return Err(DataFlowError::Cancelled);}
        if !complete && phase>0 && compute.participants.values().any(|p|p.phases[phase as usize-1]!=Phase::Complete) {
            return Err(DataFlowError::Busy("previous computation phase is incomplete".into()));
        }
        let participant=compute.participants.get_mut(&participant).filter(|p|p.owner==worker)
            .ok_or_else(||DataFlowError::Invalid("computation worker does not own participant".into()))?;
        let current=&mut participant.phases[phase as usize];
        if complete {
            if *current!=Phase::Claimed && *current!=Phase::Complete {return Err(DataFlowError::Stale("computation was not claimed".into()));}
            if unknown.is_none() {*current=Phase::Complete;}
        } else {
            if unknown.is_some() || *current!=Phase::Unclaimed {return Err(DataFlowError::Stale("computation phase already claimed or closed".into()));}
            *current=Phase::Claimed;
        }
        if let Some(reason)=unknown {compute.unknown=Some(reason);}
        drop(compute);drop(state);work.events.notify();self.shared.events.notify();
        Ok(json!({"operation":operation,"phase":phase,"completed":complete}))
    }
}
pub(crate) async fn run(shared:&Shared,wave:Vec<(u64,Pending)>)->worker::Finished {
    wave.into_iter().map(|(id,pending)| {
        let WorkPlan::Computation(work)=&pending.plan else {unreachable!()};
        shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication();
        let (event,outcome)=match work.events.take() {
            Ok(_)=>(Event::CommitConfirmed,Outcome::ResourcesReleased),
            Err(DataFlowError::Cancelled)=>(Event::AbortConfirmed,Outcome::Cancelled),
            Err(error)=>(Event::CompletionUnknown,Outcome::from_error(error)),
        };
        (id,pending,event,Some(outcome))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(phases: Vec<Phase>) -> (ComputationFence, Arc<AtomicBool>) {
        let closed = Arc::new(AtomicBool::new(false));
        let fence = ComputationFence { state: Mutex::new(ComputationState {
            participants: BTreeMap::from([(7, Participant {
                owner: OwnerToken { epoch: 1, id: 2 }, closed: closed.clone(), phases,
            })]), cancelled: false, unknown: None,
        }) };
        (fence, closed)
    }
    #[test]
    fn cancellation_waits_for_claimed_physical_completion() {
        let (fence, _) = fixture(vec![Phase::Claimed, Phase::Unclaimed]);
        assert!(fence.poll(true).is_pending());
        assert!(fence.state.lock().participants[&7].phases[1] == Phase::Cancelled);
        fence.state.lock().participants.get_mut(&7).unwrap().phases[0] = Phase::Complete;
        assert!(matches!(fence.poll(false), Poll::Ready(ProducerOutcome::Cancelled)));
    }
    #[test]
    fn unclaimed_cancel_requires_no_fabricated_device_completion() {
        let (fence, _) = fixture(vec![Phase::Unclaimed, Phase::Unclaimed]);
        assert!(matches!(fence.poll(true), Poll::Ready(ProducerOutcome::Cancelled)));
    }
    #[test]
    fn successful_describe_does_not_complete_unclaimed_write() {
        let (fence, _) = fixture(vec![Phase::Complete, Phase::Unclaimed]);
        assert!(fence.poll(false).is_pending());
        fence.state.lock().participants.get_mut(&7).unwrap().phases[1] = Phase::Complete;
        assert!(matches!(fence.poll(false), Poll::Ready(ProducerOutcome::Complete)));
    }
    #[test]
    fn worker_loss_after_claim_is_unknown_even_when_cancelled() {
        let (fence, closed) = fixture(vec![Phase::Claimed, Phase::Unclaimed]);
        closed.store(true, Ordering::Release);
        assert!(matches!(fence.poll(true), Poll::Ready(ProducerOutcome::Unknown(_))));
    }
    #[test]
    fn explicit_unknown_cannot_become_cancelled_success() {
        let (fence, _) = fixture(vec![Phase::Complete]);
        fence.state.lock().unknown = Some("device callback failed".into());
        assert!(matches!(fence.poll(true), Poll::Ready(ProducerOutcome::Unknown(_))));
    }
}
