//! Named reference operations. One lock order for handoff and multi-owner fan-out.
use super::*;
impl TmpParams {
    pub(super) fn check_generations(owner: &Owner, count: usize) -> Result<()> {
        owner.generation.checked_add(count as u64)
            .ok_or_else(|| DataFlowError::Exhausted("temporary binding sequence".into())).map(|_| ())
    }
    // Call only after whole-batch name/count/generation preflight under this lock.
    pub(super) fn install(owner: &mut Owner, id: OwnerId, name: String, lease: Arc<BufferLease>, request: Option<Arc<RequestScope>>) -> TmpBinding {
        owner.generation += 1;
        let output = Output {generation:owner.generation,lease,request};
        let binding = output.binding(id,&name); owner.outputs.insert(name,output); binding
    }
    pub(super) fn selection(&self, names: &[String]) -> Result<()> {
        if names.is_empty() || names.len() > self.limits.max_outputs_per_owner
            || names.iter().any(|n|n.is_empty() || n.len()>512)
            || names.iter().collect::<HashSet<_>>().len() != names.len() {
            return Err(DataFlowError::Invalid("temporary name selection".into()));
        }
        Ok(())
    }
    pub(super) fn admit_names(&self, owner: &Owner, names: &[String]) -> Result<()> {
        Self::active(owner)?;
        if owner.outputs.len()+names.len()>self.limits.max_outputs_per_owner {
            return Err(self.output_limit_error(owner,names.len()));
        }
        if names.iter().any(|name|owner.outputs.contains_key(name)) {
            return Err(DataFlowError::Busy("temporary output already published".into()));
        }
        Self::check_generations(owner,names.len())
    }
    /// Compare-and-release: replay cannot remove a newer binding of the name.
    /// False means the selected binding is no longer installed. No tombstones.
    pub fn release_batch(&self, id: OwnerId, bindings: &[TmpBinding]) -> Result<Vec<bool>> {
        let names: Vec<_> = bindings.iter().map(|b|b.name.clone()).collect();
        self.selection(&names)?; let scope = self.lookup(id)?;
        let (released,retired) = {
            let mut owner = scope.lock(); Self::active(&owner)?;
            if bindings.iter().any(|b|b.owner != id || b.generation == 0 || b.generation > owner.generation) {
                return Err(DataFlowError::Invalid("temporary release binding".into()));
            }
            let mut retired = Vec::new();
            let released = bindings.iter().map(|b| {
                let matches = owner.outputs.get(&b.name).is_some_and(|o|o.generation == b.generation);
                if matches { retired.push(owner.outputs.remove(&b.name).unwrap()); }
                matches
            }).collect();
            (released,retired)
        };
        drop(retired); Ok(released)
    }
    pub fn handoff(&self, source: OwnerId, target: OwnerId, names: &[String]) -> Result<Vec<TmpBinding>> {
        self.transfer_refs(source,&[ShareTarget {owner:target,names:names.to_vec()}],None,true)
    }
    /// Atomically add references to every destination, with no byte copy.
    /// A bad/missing/closed target leaves all other destinations unchanged.
    pub fn share_batch(&self, source: OwnerId, targets: &[ShareTarget]) -> Result<Vec<TmpBinding>> {
        self.transfer_refs(source,targets,None,false)
    }
    pub fn transfer_request_refs(&self, source: OwnerId, targets: &[ShareTarget],
        requests: &[Arc<RequestScope>], moving: bool) -> Result<Vec<TmpBinding>> {
        if targets.len()!=requests.len() || (moving && targets.len()!=1)
            || targets.iter().zip(requests).any(|(t,r)|t.owner!=r.owner()) {
            return Err(DataFlowError::Invalid("temporary target request scopes".into()));
        }
        self.transfer_refs(source,targets,Some(requests),moving)
    }
    fn transfer_refs(&self, source: OwnerId, targets: &[ShareTarget], requests: Option<&[Arc<RequestScope>]>, moving: bool) -> Result<Vec<TmpBinding>> {
        if targets.is_empty() || targets.len()>256 || targets.iter().map(|t|t.names.len()).sum::<usize>()>4096 {
            return Err(DataFlowError::Invalid("temporary fan-out bounds".into()));
        }
        let mut ids = HashSet::from([source]);
        for target in targets {
            self.selection(&target.names)?;
            if !ids.insert(target.owner) { return Err(DataFlowError::Invalid("duplicate temporary target or source".into())); }
        }
        let mut scopes = ids.into_iter().map(|id|Ok((id.id,self.lookup(id)?))).collect::<Result<Vec<_>>>()?;
        scopes.sort_unstable_by_key(|(id,_)|*id);
        let source_index = scopes.binary_search_by_key(&source.id,|(id,_)|*id).unwrap();
        let mut owners: Vec<_> = scopes.iter().map(|(_,scope)|scope.lock()).collect();
        Self::active(&owners[source_index])?;
        let mut prepared = Vec::with_capacity(targets.len());
        for (target_index,target) in targets.iter().enumerate() {
            let index = scopes.binary_search_by_key(&target.owner.id,|(id,_)|*id).unwrap();
            self.admit_names(&owners[index],&target.names)?;
            let request=requests.map(|r|&r[target_index]);Self::check_request(request)?;
            let refs = target.names.iter().map(|name| {
                let output = owners[source_index].outputs.get(name)
                    .ok_or_else(||DataFlowError::NotFound("temporary share source".into()))?;
                output.check()?;
                Ok((name.clone(),output.lease.for_request(request)?))
            }).collect::<Result<Vec<_>>>()?;
            prepared.push((target.owner,index,refs,request.cloned()));
        }
        let mut bindings = Vec::new();
        for (id,index,refs,request) in prepared {
            for (name,lease) in refs { bindings.push(Self::install(&mut owners[index],id,name,lease,request.clone())); }
        }
        if moving { for name in &targets[0].names { owners[source_index].outputs.remove(name); } }
        Ok(bindings)
    }
}
