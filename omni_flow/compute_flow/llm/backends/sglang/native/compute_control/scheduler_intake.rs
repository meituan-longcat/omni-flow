//! Per-row outcomes for one complete original receive roster. This is transient
//! collective data only; capacity and request lifetime stay on Owner.entries.
use super::*;
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Rejection {pub(crate) status:u16,pub(crate) message:String}
impl Rejection {
    pub(crate) fn invalid(message:impl Into<String>)->Self {Self{status:400,message:message.into()}}
    pub(crate) fn unavailable(message:impl Into<String>)->Self {Self{status:503,message:message.into()}}
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct IntakeFrame {
    protocol:String,sequence:u64,identities:Vec<Identity>,
    errors:Vec<Option<Rejection>>,available:usize,failure:Option<String>,
}
const ROW_PROTOCOL:&str="omni.compute.intake-rows.v1";
fn bytes(sequence:u64,members:&[Member],errors:Vec<Option<Rejection>>,available:usize)->Vec<u8> {
    let failure=(errors.len()!=members.len()).then(||"intake outcome row count differs".into());
    let frame=IntakeFrame{protocol:ROW_PROTOCOL.into(),sequence,identities:members.iter().map(|row|row.identity.clone()).collect(),errors,available,failure};
    match serde_json::to_vec(&frame) {
        Ok(bytes) if bytes.len()<=omni_native_runtime::DEFAULT_MAX_FRAME_BYTES-14=>bytes,
        _=>serde_json::to_vec(&IntakeFrame{protocol:ROW_PROTOCOL.into(),sequence,identities:vec![],errors:vec![],available:0,
            failure:Some("intake checkpoint exceeds collective frame bound".into())}).unwrap_or_else(|_|b"{}".to_vec()),
    }
}
fn merge_rows(sequence:u64,members:&[Member],frames:&[Vec<u8>],size:usize)->Result<Vec<Option<Rejection>>> {
    if size==0 || frames.len()!=size {return Err(DataFlowError::Quarantined("intake checkpoint rank coverage differs".into()));}
    let identities=members.iter().map(|row|&row.identity).collect::<Vec<_>>();
    let mut outcomes:Vec<Option<Rejection>>=vec![None;members.len()];let mut available=usize::MAX;
    for (rank,bytes) in frames.iter().enumerate() {
        let frame:IntakeFrame=serde_json::from_slice(bytes).map_err(|error|DataFlowError::Quarantined(format!("invalid intake checkpoint: {error}")))?;
        if frame.protocol!=ROW_PROTOCOL || frame.sequence!=sequence || frame.identities.iter().collect::<Vec<_>>()!=identities
            || frame.errors.len()!=members.len() || frame.failure.is_some()
            || frame.errors.iter().flatten().any(|error|!matches!(error.status,400|503)) {
            return Err(DataFlowError::Quarantined(format!("rank {rank}: intake cohort/order/sequence invalid: {:?}",frame.failure)));
        }
        available=available.min(frame.available);
        for (outcome,error) in outcomes.iter_mut().zip(frame.errors) {if let Some(error)=error {
            let previous=outcome.take();
            *outcome=Some(match previous {
                None=>Rejection{status:error.status,message:format!("rank {rank}: {}",error.message)},
                Some(previous)=>Rejection{status:previous.status.max(error.status),message:format!("{}; rank {rank}: {}",previous.message,error.message)},
            });
        }}
    }
    // Count only the rows the complete original cohort actually agreed to
    // admit. A peer-invalid row cannot consume a healthy neighbour's capacity.
    let mut processed=std::collections::HashSet::new();
    for index in 0..members.len() {
        if !processed.insert(index) {continue;}
        let selected=if let Some(group)=&members[index].identity.group {
            members.iter().enumerate().filter_map(|(peer,row)|(row.identity.group.as_ref()==Some(group)).then_some(peer)).collect::<Vec<_>>()
        }else{vec![index]};
        processed.extend(selected.iter().copied());
        let rejected=selected.iter().find_map(|index|outcomes[*index].clone());
        let rejected=rejected.or_else(||(selected.len()>available).then(||Rejection::unavailable("original generation owner capacity/identity space is full")));
        if let Some(rejected)=rejected {for index in selected {if outcomes[index].is_none(){outcomes[index]=Some(rejected.clone());}}}
        else{available-=selected.len();}
    }
    Ok(outcomes)
}
impl SchedulerAdmission {
    pub(crate) fn intake_rows_owned(&mut self,host:&omni_native_runtime::task::ComputeHostToken,sequence:u64,members:&[Member],errors:Vec<Option<Rejection>>,available:usize)->Result<Vec<Option<Rejection>>> {
        self.owner.check_native()?;
        if self.unconfirmed.load(Ordering::Acquire) {return Err(DataFlowError::Quarantined("scheduler checkpoint binding is unconfirmed".into()));}
        let mut accepted=AcceptedIntake{driver:self,confirmed:false};
        let gathered=self.collective.observe_all_gather_bytes(host,sequence,&bytes(sequence,members,errors,available))
            .map_err(|error|DataFlowError::Quarantined(format!("original intake checkpoint unconfirmed: {error}")))?;
        let result=merge_rows(sequence,members,&gathered,self.collective.identity.members.len());
        if result.is_ok(){accepted.confirmed=true;}
        result
    }
}
pub(crate) fn singleton_rows(owner:&Owner,sequence:u64,members:&[Member],errors:Vec<Option<Rejection>>,available:usize)->Result<Vec<Option<Rejection>>> {
    owner.check_native()?;
    if owner.launch.get().is_none_or(|launch|launch.binding.tp_size!=1) {return Err(DataFlowError::Invalid("local intake requires actual singleton topology".into()));}
    merge_rows(sequence,members,&[bytes(sequence,members,errors,available)],1)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn cohort()->Vec<Member> {(0..3).map(|id|Member{id,identity:Identity{rid:format!("row-{id}"),group:None}}).collect()}
    #[test]
    fn peer_invalid_row_does_not_consume_capacity_for_healthy_rows() {
        let rows=cohort();
        let frames=vec![bytes(3,&rows,vec![None,None,None],2),bytes(3,&rows,vec![Some(Rejection::invalid("bad metadata")),None,None],2)];
        let decisions=merge_rows(3,&rows,&frames,2).unwrap();
        assert!(decisions[0].is_some());assert!(decisions[1].is_none());assert!(decisions[2].is_none());
        let frames=vec![bytes(3,&rows,vec![None,None,None],1),bytes(3,&rows,vec![None,None,None],2)];
        let decisions=merge_rows(3,&rows,&frames,2).unwrap();
        assert!(decisions[0].is_none());assert_eq!(decisions[1].as_ref().unwrap().status,503);assert!(decisions[2].is_some());
    }
    #[test]
    fn swapped_peer_roster_is_unconfirmed_even_when_rejecting_one_row() {
        let rows=cohort();let mut swapped=cohort();swapped.swap(0,1);
        assert!(merge_rows(8,&rows,&[bytes(8,&rows,vec![Some(Rejection::invalid("bad")),None,None],3),bytes(8,&swapped,vec![None,None,None],3)],2).is_err());
    }
    #[test]
    fn atomic_group_is_charged_and_rejected_as_a_unit_without_harming_independent_row() {
        let mut rows=cohort();for row in &mut rows[..2]{row.identity.group=Some(("s".into(),"g".into()));}
        let decisions=merge_rows(1,&rows,&[bytes(1,&rows,vec![None,None,None],1)],1).unwrap();
        assert!(decisions[0].is_some() && decisions[1].is_some());assert!(decisions[2].is_none());
    }
}
