//! Serving admission borrows canonical request operations, never a second
//! resource inventory. Drain closes admission until all original operations finish.
//! Runtime model replacement is not part of this protocol.
use super::*;
use serde_json::{json,Value};

#[derive(Clone,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServingDeclaration {pub revision:String,pub participants:Vec<u32>,#[serde(default="default_bundle")]pub bundle:Vec<String>}
fn default_bundle()->Vec<String> {vec!["engine".into()]}
#[derive(Clone,Copy,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServingBorrow {pub serving_owner:OwnerToken,pub serving_request:u64,pub epoch:u64}
#[derive(Clone,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServingParticipant {pub participant:u32,pub owner:OwnerToken}
pub(super) struct ServingState {pub(super) declaration:ServingDeclaration,pub(super) workers:BTreeMap<u32,OwnerToken>,epoch:u64,closing:Option<u64>,last_update:u64}

pub(super) fn serving(state:&State,owner:OwnerToken,request:u64)->Result<&ServingState> {
    let record=state.owners.get(&owner.id).and_then(|o|o.requests.get(&request))
        .ok_or_else(||DataFlowError::Stale("serving registration request is absent".into()))?;
    if record.cancelled || record.releasing || record.released {return Err(DataFlowError::Stale("serving registration request is closing".into()));}
    if let Some(scope)=&record.scope {scope.check()?;}
    record.serving.as_ref().ok_or_else(||DataFlowError::Invalid("request is not a serving binding".into()))
}
fn report(state:&State,owner:OwnerToken,request:u64)->Result<Value> {
    let binding=serving(state,owner,request)?;
    let mut active=0usize;let mut sample=Vec::new();
    for (owner_id,record) in &state.owners {for (request_id,activation) in &record.requests {
        for (operation,borrow) in &activation.serving_borrows {
            if borrow.serving_owner==owner && borrow.serving_request==request {
                active+=1;
                if sample.len()<64 {sample.push(json!({"owner":owner_id,"request":request_id,"operation":operation,"epoch":borrow.epoch}));}
            }
        }
    }}
    Ok(json!({"owner":owner,"request":request,"epoch":binding.epoch,
        "revision":binding.declaration.revision,"participants":binding.declaration.participants,
        "workers":binding.workers.iter().map(|(participant,owner)|ServingParticipant {participant:*participant,owner:*owner}).collect::<Vec<_>>(),
        "bundle":binding.declaration.bundle,
        "closing_operation":binding.closing,"admission_open":binding.closing.is_none(),
        "active_activations":active,"drained":active==0,"activations":sample}))
}
impl PhysicalTransfers {    // Owner records survive EOF until physical drain. Presence alone therefore
    // does not authorize new work on a serving worker that has already closed.
    fn check_serving_workers(&self,state:&State,binding:&ServingState)->Result<()> {
        for worker in binding.workers.values() {
            self.check_owner(state,*worker)?;
            if state.owners[&worker.id].closed() {return Err(DataFlowError::Stale("serving worker is closed".into()));}
        }
        Ok(())
    }

    pub fn register_serving(&self,owner:OwnerToken,request:u64,declaration:ServingDeclaration)->Result<Value> {
        if declaration.revision.is_empty() || declaration.revision.len()>4096 || declaration.participants.is_empty()
            || declaration.participants.len()>256 || declaration.participants.iter().collect::<HashSet<_>>().len()!=declaration.participants.len()
            || declaration.bundle.is_empty() || declaration.bundle.len()>16
            || declaration.bundle.iter().any(|key|key.is_empty() || key.len()>128)
            || declaration.bundle.iter().collect::<HashSet<_>>().len()!=declaration.bundle.len() {
            return Err(DataFlowError::Invalid("serving revision/participant declaration".into()));
        }
        self.request_scopes(&[(owner,request)])?;
        let mut state=self.shared.state.lock();self.check_submission(&state,owner,request,&[])?;
        let record=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap();
        if let Some(binding)=&record.serving {
            if binding.declaration!=declaration {return Err(DataFlowError::Invalid("serving declaration is immutable".into()));}
        } else {record.serving=Some(ServingState {declaration,workers:BTreeMap::new(),epoch:1,closing:None,last_update:0});}
        report(&state,owner,request)
    }
    pub fn bind_serving_participants(&self,owner:OwnerToken,request:u64,workers:Vec<ServingParticipant>)->Result<Value> {
        let mut state=self.shared.state.lock();self.check_submission(&state,owner,request,&[])?;
        let current=serving(&state,owner,request)?;
        let selected=workers.iter().map(|worker|(worker.participant,worker.owner)).collect::<BTreeMap<_,_>>();
        if selected.len()!=workers.len() || selected.keys().copied().collect::<BTreeSet<_>>()
            !=current.declaration.participants.iter().copied().collect::<BTreeSet<_>>() {
            return Err(DataFlowError::Invalid("serving worker binding must cover each explicit participant exactly once".into()));
        }
        if !current.workers.is_empty() && current.workers!=selected {
            return Err(DataFlowError::Invalid("serving worker ownership is immutable".into()));
        }
        for worker in selected.values() {self.check_owner(&state,*worker)?;}
        state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap().serving.as_mut().unwrap().workers=selected;
        report(&state,owner,request)
    }
    pub fn admit_serving_operation(&self,owner:OwnerToken,request:u64,operation:u64,borrow:ServingBorrow)->Result<Value> {
        if operation==0 || borrow.serving_owner!=owner || borrow.serving_request==request {
            return Err(DataFlowError::Invalid("serving admission requires original owner and separate activation scope".into()));
        }
        self.request_scopes(&[(owner,request)])?;
        let mut state=self.shared.state.lock();self.check_submission(&state,owner,request,&[])?;
        let binding=serving(&state,owner,borrow.serving_request)?;
        if binding.epoch!=borrow.epoch {return Err(DataFlowError::Stale("serving admission epoch changed".into()));}
        let record=&state.owners[&owner.id].requests[&request];
        if let Some(parent)=&state.owners[&owner.id].requests[&borrow.serving_request].scope {
            record.scope.as_ref().unwrap().inherit_admission(parent)?;
        }
        if let Some(existing)=record.serving_borrows.get(&operation) {
            if *existing!=borrow {return Err(DataFlowError::Invalid("activation serving binding changed".into()));}
            return Ok(json!({"admitted":true,"epoch":borrow.epoch,"operation":operation}));
        }
        if binding.closing.is_some() {return Err(DataFlowError::Busy("serving revision admission is draining".into()));}
        self.check_serving_workers(&state,binding)?;
        if record.abandoned_serving.contains_key(&operation) || record.operations.contains_key(&operation) || retired_native_operation(&state,owner,request,operation)
            || record.retired_operation.is_some_and(|last|operation<=last) {
            return Err(DataFlowError::Stale("serving admission must precede the original operation".into()));
        }
        let indexed=record.operations.len()+record.retired_native.len()+record.abandoned_serving.len()
            +record.serving_borrows.keys().filter(|op|!record.operations.contains_key(op)).count();
        if indexed>=REQUEST_OPERATION_LIMIT {return Err(DataFlowError::Capacity("serving activation operation bound".into()));}
        state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap().serving_borrows.insert(operation,borrow);
        Ok(json!({"admitted":true,"epoch":borrow.epoch,"operation":operation}))
    }
    pub fn abort_unsubmitted_serving_operation(&self,owner:OwnerToken,request:u64,operation:u64,expected:ServingBorrow)->Result<Value> {
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let record=state.owners.get_mut(&owner.id).and_then(|owner|owner.requests.get_mut(&request))
            .ok_or_else(||DataFlowError::Stale("serving activation request absent".into()))?;
        if let Some(previous)=record.abandoned_serving.get(&operation) {
            if *previous!=expected {return Err(DataFlowError::Invalid("abandoned serving binding changed".into()));}
            return Ok(json!({"aborted":true,"operation":operation}));
        }
        if record.serving_borrows.get(&operation)!=Some(&expected) {
            return Err(DataFlowError::Stale("unsubmitted serving binding absent or changed".into()));
        }
        if record.operations.contains_key(&operation) {
            return Err(DataFlowError::Busy("serving operation already submitted; physical completion is required".into()));
        }
        // Replace the reservation in the same bounded operation index. This is
        // explicitly NOT a successful native completion/producer receipt.
        record.abandoned_serving.insert(operation,expected);
        record.serving_borrows.remove(&operation);
        drop(state);self.shared.events.notify();
        Ok(json!({"aborted":true,"operation":operation}))
    }
    pub fn serving_status(&self,owner:OwnerToken,request:u64)->Result<Value> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;report(&state,owner,request)
    }
    pub async fn wait_serving_drained(&self,owner:OwnerToken,request:u64,epoch:u64,operation:u64)->Result<Value> {
        loop {
            let observed=self.shared.events.observe();
            let status=self.serving_status(owner,request)?;
            if status["epoch"].as_u64()!=Some(epoch) || status["closing_operation"].as_u64()!=Some(operation) {
                return Err(DataFlowError::Stale("serving drain observer lost its closing epoch".into()));
            }
            if status["drained"]==true {return Ok(status);}
            self.shared.events.wait_changed_async(observed).await;
        }
    }
    pub fn begin_serving_drain(&self,owner:OwnerToken,request:u64,epoch:u64,operation:u64)->Result<Value> {
        if operation==0 {return Err(DataFlowError::Invalid("serving update operation must be nonzero".into()));}
        let mut state=self.shared.state.lock();self.check_submission(&state,owner,request,&[])?;
        let current=serving(&state,owner,request)?;
        if current.epoch!=epoch {return Err(DataFlowError::Stale("serving update epoch changed".into()));}
        if let Some(existing)=current.closing {
            if existing!=operation {return Err(DataFlowError::Busy("another serving update owns admission".into()));}
        } else {
            if operation<=current.last_update {return Err(DataFlowError::Stale("serving update operation was already used".into()));}
            let binding=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap().serving.as_mut().unwrap();
            binding.closing=Some(operation);binding.last_update=operation;
        }
        report(&state,owner,request)
    }
    pub fn abort_serving_drain(&self,owner:OwnerToken,request:u64,epoch:u64,operation:u64)->Result<Value> {
        let mut state=self.shared.state.lock();self.check_submission(&state,owner,request,&[])?;
        let current=serving(&state,owner,request)?;
        if current.epoch!=epoch || current.closing!=Some(operation) {return Err(DataFlowError::Stale("serving abort does not own the closing epoch".into()));}
        state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap().serving.as_mut().unwrap().closing=None;
        let result=report(&state,owner,request);
        drop(state);self.shared.events.notify();result
    }
}

impl PhysicalTransfers {
    /// Validate all serving bindings before enqueue, while holding the same
    /// scheduler lock through enqueue, operation registration and commit below.
    /// The caller verifies bindings name original allocation IDs in this DAG,
    /// not scheduler job IDs or its early preparation receipt operation.
    /// Include bindings in the immutable DAG digest before calling this method.
    /// A completely registered replay should return its original reports before
    /// calling here: it must neither reopen admission nor resurrect released loans.
    /// Validate an already admitted future producer. This is a read-only use
    /// of the original ledger; preparation cancellation must not abort its loan.
    pub(super) fn validate_existing_serving_dependencies_locked(&self,state:&State,
        owner:OwnerToken,request:u64,bindings:&[(u64,ServingBorrow)])->Result<()> {
        if bindings.is_empty() {return Ok(());}
        self.check_submission(state,owner,request,&[])?;
        if bindings.len()>256 {return Err(DataFlowError::Invalid("existing serving dependency bound".into()));}
        let record=state.owners[&owner.id].requests.get(&request)
            .ok_or_else(||DataFlowError::Stale("existing serving request scope absent".into()))?;
        let mut seen=HashSet::new();
        for (operation,borrow) in bindings {
            if *operation==0 || !seen.insert(*operation) || borrow.serving_owner!=owner
                || borrow.serving_request==request {
                return Err(DataFlowError::Invalid("existing serving dependency identity".into()));
            }
            let binding=serving(state,owner,borrow.serving_request)?;
            if binding.epoch!=borrow.epoch || record.serving_borrows.get(operation)!=Some(borrow)
                || record.abandoned_serving.contains_key(operation) || record.operations.contains_key(operation)
                || retired_native_operation(state,owner,request,*operation) {
                return Err(DataFlowError::Stale("existing future serving admission unavailable".into()));
            }
            // An original loan remains valid during deployment drain. No new
            // worker admission or scope inheritance is performed here.
        }
        Ok(())
    }
    pub(super) fn validate_serving_admissions_locked(&self,state:&State,owner:OwnerToken,request:u64,
        bindings:&[(u64,ServingBorrow)])->Result<()> {
        self.check_submission(state,owner,request,&[])?;
        if bindings.is_empty() {return Ok(());}
        if bindings.len()>256 {return Err(DataFlowError::Invalid("serving batch original operation bound".into()));}
        let record=state.owners[&owner.id].requests.get(&request)
            .ok_or_else(||DataFlowError::Stale("serving batch request scope absent".into()))?;
        let scope=record.scope.as_ref().ok_or_else(||DataFlowError::Stale("serving batch request scope absent".into()))?;
        scope.check()?;
        let mut seen=HashSet::new();let mut extra=0;
        for (operation,borrow) in bindings {
            if *operation==0 || !seen.insert(*operation) || borrow.serving_owner!=owner
                || borrow.serving_request==request {
                return Err(DataFlowError::Invalid("serving batch requires unique original operations and owner".into()));
            }
            let binding=serving(state,owner,borrow.serving_request)?;
            if binding.epoch!=borrow.epoch {return Err(DataFlowError::Stale("serving admission epoch changed".into()));}
            if let Some(existing)=record.serving_borrows.get(operation) {
                if existing!=borrow {return Err(DataFlowError::Invalid("activation serving binding changed".into()));}
                // Existing admission survives a later drain. Preserve direct
                // admission replay behavior, including its worker-close ordering.
                continue;
            }
            if binding.closing.is_some() {return Err(DataFlowError::Busy("serving revision admission is draining".into()));}
            self.check_serving_workers(state,binding)?;
            if record.abandoned_serving.contains_key(operation) || record.operations.contains_key(operation)
                || retired_native_operation(state,owner,request,*operation)
                || record.retired_operation.is_some_and(|last|*operation<=last) {
                return Err(DataFlowError::Stale("serving admission must precede the original operation".into()));
            }
            extra+=1;
        }
        let indexed=record.operations.len()+record.retired_native.len()+record.abandoned_serving.len()
            +record.serving_borrows.keys().filter(|operation|!record.operations.contains_key(operation)).count();
        if indexed+extra>REQUEST_OPERATION_LIMIT {return Err(DataFlowError::Capacity("serving activation operation bound".into()));}
        // All structural checks precede monotonic scope inheritance. OnceLock
        // admission is deliberately never rolled back: enqueue rejection may
        // leave the request constrained to this deployment, but no serving loan.
        // This is the same admission fence as direct admission, not a new owner.
        for (_,borrow) in bindings {
            if let Some(parent)=&state.owners[&owner.id].requests[&borrow.serving_request].scope {
                scope.inherit_admission(parent)?;
            }
        }
        Ok(())
    }
    /// Infallible commit after successful enqueue, under the uninterrupted lock
    /// used by validation. The caller registers the corresponding original
    /// Entries before unlocking, without further fallible operations. On any
    /// earlier error do not call this or create abandoned-serving tombstones.
    pub(super) fn commit_serving_admissions_locked(state:&mut State,owner:OwnerToken,request:u64,
        bindings:&[(u64,ServingBorrow)]) {
        if bindings.is_empty() {return;}
        let record=state.owners.get_mut(&owner.id).expect("validated serving owner")
            .requests.get_mut(&request).expect("validated serving request");
        for (operation,borrow) in bindings {
            let previous=record.serving_borrows.insert(*operation,*borrow);
            assert!(previous.is_none_or(|previous|previous==*borrow),"validated serving binding changed under scheduler lock");
        }
    }
}

#[cfg(test)]
#[path="serving_batch_tests.rs"]
mod batch_tests;
