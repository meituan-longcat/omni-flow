//! Bounded request fanout uses the existing scheduler records and physical fence.
use super::*;

/// Borrow canonical family scopes for physical-footprint diagnostics. No new
/// inventory: actual allocations still come from TmpParams and native grants.
pub(in super::super) fn family_scopes(state:&State,scope:&Arc<RequestScope>)->Option<Vec<Arc<RequestScope>>> {
    let owner=state.owners.get(&scope.owner().id)?;
    let request=owner.requests.get(&scope.request())?;
    if request.parent.is_none() && request.children.is_empty() {return None;}
    let parent=request.parent.unwrap_or(scope.request());
    let parent_record=owner.requests.get(&parent)?;
    Some(std::iter::once(parent).chain(parent_record.children.iter().copied())
        .filter_map(|id|owner.requests.get(&id).and_then(|record|record.scope.clone())).collect())
}

impl PhysicalTransfers {
    /// Admit one level of independent children atomically. A child may own all
    /// ordinary operations, but cannot itself fan out. Identities are immutable;
    /// replaying a partially retired family never recreates retired children.
    pub fn begin_request_children(&self, owner:OwnerToken, parent:u64, children:&[(u64,String)])
        -> Result<()> {
        self.begin_request_children_inner(owner,parent,None,children)
    }
    /// Admit another complete batch under the original parent. Replays only
    /// acknowledge the immutable roster; they never revive retired children.
    /// This does not permit nested families or mixing with legacy fanout.
    pub fn begin_request_child_batch(&self,owner:OwnerToken,parent:u64,batch:u64,children:&[(u64,String)])
        ->Result<()> {
        if batch==0 {return Err(DataFlowError::Invalid("child batch identity".into()));}
        self.begin_request_children_inner(owner,parent,Some(batch),children)
    }
    fn begin_request_children_inner(&self,owner:OwnerToken,parent:u64,batch:Option<u64>,children:&[(u64,String)])
        ->Result<()> {
        if children.is_empty() || children.len()>256 {
            return Err(DataFlowError::Invalid("request children must contain 1..256 items".into()));
        }
        let unique:HashSet<_>=children.iter().map(|(id,_)|*id).collect();
        if unique.len()!=children.len() || unique.contains(&0) || unique.contains(&parent)
            || children.iter().any(|(_,session)|session.is_empty() || session.len()>1024 || session.contains('\0')) {
            return Err(DataFlowError::Invalid("child request identities".into()));
        }
        let digest=*blake3::hash(&serde_json::to_vec(children)?).as_bytes();
        let mut state=self.shared.state.lock();
        self.check_owner(&state,owner)?;
        if state.stopping {return Err(DataFlowError::Stopping);}
        let scope=&state.owners[&owner.id];
        let record=scope.requests.get(&parent).ok_or_else(||DataFlowError::NotFound("parent request is not admitted".into()))?;
        if scope.closed() || record.cancelled || record.releasing {return Err(DataFlowError::Cancelled);}

        if record.ephemeral_child_high.is_some() {
            return Err(DataFlowError::Invalid("ephemeral family requires its explicit admission contract".into()));
        }
        if record.parent.is_some() {
            return Err(DataFlowError::Invalid("request already belongs to a fanout family".into()));
        }
        if let Some(previous)=batch.and_then(|batch|record.child_batches.get(&batch)) {
            return if *previous==digest {Ok(())} else {
                Err(DataFlowError::Invalid("child batch replay changed its roster".into()))
            };
        }
        if !record.children.is_empty() && (batch.is_none() || record.child_batches.is_empty()) {
            return Err(DataFlowError::Invalid("request already belongs to a fanout family".into()));
        }
        // Bound retained replay metadata as well as currently live scopes.
        if record.children.len().saturating_add(children.len())>self.shared.limits.max_records {
            return Err(DataFlowError::Exhausted("request family admission history".into()));
        }
        if unique.iter().any(|id|scope.is_retired(*id) || scope.requests.contains_key(id)) {
            return Err(DataFlowError::Stale("child request identity already used".into()));
        }
        if state.requests+children.len()>self.shared.limits.max_records {
            return Err(DataFlowError::Exhausted("transfer requests".into()));
        }
        let capacity_waits_closed=record.capacity_waits_closed;
        let parent_scope=record.scope.clone();
        let owner_record=state.owners.get_mut(&owner.id).unwrap();
        // An inherited deployment fence can close during this loop. Validate
        // every child before mutating the family, so a late rejection cannot
        // leave uncounted children outside the parent's drain inventory.
        let staged=children.iter().map(|(id,session)| {
            let child_scope=Arc::new(RequestScope::new(owner,*id,owner_record.closed.clone()));
            if let Some(parent_scope)=&parent_scope {child_scope.inherit_allocation_wait(parent_scope);}
            child_scope.bind_session(session)?;
            Ok((*id,Request {parent:Some(parent),scope:Some(child_scope),capacity_waits_closed,..Default::default()}))
        }).collect::<Result<Vec<_>>>()?;
        owner_record.requests.extend(staged);
        let parent_record=owner_record.requests.get_mut(&parent).unwrap();
        parent_record.children.extend(unique);
        if let Some(batch)=batch {parent_record.child_batches.insert(batch,digest);}
        owner_record.unreleased+=children.len();state.requests+=children.len();
        Ok(())
    }

    /// Snapshot only for facade reference cleanup; it is not a lifecycle owner.
    pub fn request_family(&self,owner:OwnerToken,request:u64)->Result<Vec<u64>> {
        let state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let mut ids=state.owners[&owner.id].requests.get(&request)
            .map(|record|record.children.iter().copied().collect::<Vec<_>>()).unwrap_or_default();
        ids.push(request);Ok(ids)
    }
}

pub(in super::super) fn cleanup_ready(state:&State,id:u64)->bool {
    let Some(binding)=state.jobs[&id].binding else {return false;};
    let Some(owner)=state.owners.get(&binding.owner) else {return false;};
    let Some(record)=owner.requests.get(&binding.request) else {return false;};
    let cleanup=&state.jobs[&id];
    if cleanup.preparation_admission_closed() {
        let batch=cleanup.preparation_batch.as_ref().expect("closed original preparation");
        let jobs=batch.operations.iter().filter_map(|operation|record.operations.get(operation).map(|entry|entry.job)).collect::<HashSet<_>>();
        // Batch cancellation cannot release read leases ahead of an accepted
        // physical sibling or a dependent outside this exact original batch.
        return !preparation_batch::has_active_external_borrow(state,binding,batch,&jobs)
            && jobs.iter().all(|id|state.jobs[id].cleanup || state.jobs[id].releasable())
            && !record.operations.values().any(|entry|!jobs.contains(&entry.job) && state.jobs[&entry.job].pending.as_ref().is_some_and(|pending|
                pending.after.iter().any(|parent|jobs.contains(parent))
                || frontiers::dependency_jobs(state,&pending.frontier).iter().any(|parent|jobs.contains(parent))));
    }
    (record.releasing || owner.closed())
        && record.children.iter().all(|child|!owner.requests.contains_key(child))
        && record.operations.values().all(|entry| {
        let job=&state.jobs[&entry.job];job.cleanup || job.releasable()
    })
}

pub(in super::super) fn child_of(state:&State,owner:OwnerToken,parent:u64,child:u64)->bool {
    state.owners.get(&owner.id).and_then(|owner|owner.requests.get(&child)).is_some_and(|record|record.parent==Some(parent))
}

/// Validated scopes, not a second family registry. The caller must keep the
/// same scheduler lock from stage through commit, and commit only after every
/// other member of its atomic admission has been validated. Dropping a stage
/// leaves the original family untouched.
pub(super) struct StagedChildBatch {
    owner:OwnerToken,parent:u64,batch:u64,digest:[u8;32],
    children:Vec<(u64,Request)>,
}
impl StagedChildBatch {
    pub(super) fn scopes(&self)->impl Iterator<Item=(u64,&Arc<RequestScope>)> {
        self.children.iter().map(|(id,record)|(*id,record.scope.as_ref().unwrap()))
    }
    /// Infallible final mutation of the original transaction. Do not release
    /// and reacquire state between staging and this commit.
    pub(super) fn commit(self,state:&mut State) {
        let count=self.children.len();
        let owner=state.owners.get_mut(&self.owner.id).expect("staged owner");
        let parent=owner.requests.get_mut(&self.parent).expect("staged parent");
        parent.ephemeral_child_high=Some(self.batch);
        parent.child_batches.insert(self.batch,self.digest);
        parent.children.extend(self.children.iter().map(|(id,_)|*id));
        owner.requests.extend(self.children);
        owner.unreleased+=count;state.requests+=count;
    }
}
impl PhysicalTransfers {
    /// New explicit lifecycle: IDs increase per parent; live exact replays are
    /// accepted, physically retired batches return Stale. Legacy APIs retain
    /// their original permanent exact-roster replay behavior.
    pub(crate) fn begin_ephemeral_child_batch(&self,owner:OwnerToken,parent:u64,batch:u64,children:&[(u64,String)])->Result<()> {
        let mut state=self.shared.state.lock();
        if let Some(staged)=self.stage_ephemeral_child_batch(&state,owner,parent,batch,children)? {staged.commit(&mut state);}
        Ok(())
    }
    pub(super) fn stage_ephemeral_child_batch(&self,state:&State,owner:OwnerToken,parent:u64,batch:u64,
        children:&[(u64,String)])->Result<Option<StagedChildBatch>> {
        self.check_owner(state,owner)?;
        if state.stopping {return Err(DataFlowError::Stopping);}
        if batch==0 || children.is_empty() || children.len()>256 {return Err(DataFlowError::Invalid("ephemeral child batch bounds".into()));}
        let ids=children.iter().map(|(id,_)|*id).collect::<HashSet<_>>();
        if ids.len()!=children.len() || ids.contains(&0) || ids.contains(&parent)
            || children.iter().any(|(_,session)|session.is_empty() || session.len()>1024 || session.contains('\0')) {
            return Err(DataFlowError::Invalid("ephemeral child identities".into()));
        }
        let digest=*blake3::hash(&serde_json::to_vec(children)?).as_bytes();
        let owner_record=&state.owners[&owner.id];
        let record=owner_record.requests.get(&parent).ok_or_else(||DataFlowError::NotFound("ephemeral parent absent".into()))?;
        if owner_record.closed() || record.cancelled || record.releasing {return Err(DataFlowError::Cancelled);}
        if let Some(scope)=&record.scope {scope.check()?;}
        if record.parent.is_some() || (record.ephemeral_child_high.is_none() && (!record.children.is_empty() || !record.child_batches.is_empty())) {
            return Err(DataFlowError::Invalid("ephemeral batch requires an independent explicit family".into()));
        }
        if let Some(previous)=record.child_batches.get(&batch) {
            return if *previous==digest {Ok(None)}else{Err(DataFlowError::Invalid("ephemeral child replay changed roster".into()))};
        }
        if record.ephemeral_child_high.is_some_and(|high|batch<=high) {
            return Err(DataFlowError::Stale("ephemeral child batch retired or out of order".into()));
        }
        if record.children.len().saturating_add(children.len())>self.shared.limits.max_records
            || state.requests.saturating_add(children.len())>self.shared.limits.max_records {
            return Err(DataFlowError::Exhausted("ephemeral child capacity".into()));
        }
        if ids.iter().any(|id|owner_record.is_retired(*id) || owner_record.requests.contains_key(id)) {
            return Err(DataFlowError::Stale("ephemeral child identity already used".into()));
        }
        let children=children.iter().map(|(id,session)| {
            let scope=Arc::new(RequestScope::new(owner,*id,owner_record.closed.clone()));
            if let Some(parent_scope)=&record.scope {scope.inherit_allocation_wait(parent_scope);}
            scope.bind_session(session)?;
            Ok((*id,Request {parent:Some(parent),ephemeral_batch:Some(batch),scope:Some(scope),
                capacity_waits_closed:record.capacity_waits_closed,..Default::default()}))
        }).collect::<Result<Vec<_>>>()?;
        Ok(Some(StagedChildBatch {owner,parent,batch,digest,children}))
    }
}

/// Called only by reap_request after all original jobs and child scopes have
/// physically drained. Legacy families never enter this path.
pub(super) fn forget_ephemeral_child(owner:&mut Owner,child:u64,parent:Option<u64>,batch:Option<u64>) {
    let (Some(parent),Some(batch))=(parent,batch) else {return;};
    let batch_live=owner.requests.get(&parent).is_some_and(|record|record.children.iter().any(|id|owner.requests.get(id).is_some_and(|child|child.ephemeral_batch==Some(batch))));
    if let Some(record)=owner.requests.get_mut(&parent) {
        record.children.remove(&child);
        if !batch_live {record.child_batches.remove(&batch);}
    }
}

#[cfg(test)]
#[path="request_children_ephemeral_tests.rs"]
mod ephemeral_tests;
