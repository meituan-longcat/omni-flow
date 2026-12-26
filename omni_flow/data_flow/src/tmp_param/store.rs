use super::{BufferLease, OwnerId, TmpLimits, TmpOutput, TmpBinding, TmpLease, ShareTarget, CachePublication, CacheQuery, CacheHit};
use crate::types::{DataFlowError, Result};
use crate::lifecycle::RequestScope;
use parking_lot::{Mutex, RwLock};
use std::{collections::{HashMap, HashSet}, sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering}}};
mod sharing;
mod caching;
mod requests;
mod tensors;
#[derive(Default)]
struct Owner { closed: bool, parent_closed: Option<Arc<AtomicBool>>, generation: u64, outputs: HashMap<String, Output>, tensor_operations: HashMap<(u64,u64),tensors::Replay> }
struct Output { generation: u64, lease: Arc<BufferLease>, request: Option<Arc<RequestScope>> }
impl Output {
    fn check(&self) -> Result<()> {
        if let Some(scope)=&self.request { scope.check()?; }
        Ok(())
    }
    fn binding(&self, owner: OwnerId, name: &str) -> TmpBinding {
        TmpBinding { owner, name: name.into(), generation: self.generation }
    }
}
/// Registry locks only locate owners; each owner's outputs have a separate lock.
/// Handoff acquires two owner locks in id order. No registry access or I/O under
/// owner locks. Close drops large allocations after releasing all locks.
pub struct TmpParams {
    epoch: u64, next: AtomicU64, limits: TmpLimits,
    owners: RwLock<HashMap<u64, Arc<Mutex<Owner>>>>, used: Arc<Mutex<usize>>,
    cache: Mutex<super::cache::Cache>,
    demotion_notifier: Mutex<Option<Arc<dyn Fn(Vec<(String, String)>) + Send + Sync>>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pool() -> TmpParams {
        TmpParams::new(1, TmpLimits { capacity_bytes: 8, max_owners: 4, max_outputs_per_owner: 4, max_output_bytes: 8, max_cache_entries: 0 }).unwrap()
    }
    fn output() -> TmpOutput { TmpOutput { name: "x".into(), bytes: vec![1,2,3] } }

    #[test]
    fn binding_exhaustion_preflights_publish_cache_hits_and_all_share_targets() {
        let pool = TmpParams::new(1,TmpLimits {capacity_bytes:16,max_owners:4,max_outputs_per_owner:4,
            max_output_bytes:16,max_cache_entries:2}).unwrap();
        let a=pool.open().unwrap(); let b=pool.open().unwrap(); let c=pool.open().unwrap();
        pool.lookup(a).unwrap().lock().generation=u64::MAX-1;
        let last=pool.publish_batch(a,vec![output()]).unwrap().pop().unwrap().binding;
        assert_eq!(last.generation,u64::MAX);
        assert_eq!(pool.release_batch(a,&[last.clone()]).unwrap(),vec![true]);
        assert!(pool.publish_batch(a,vec![output()]).is_err()); assert_eq!(pool.used_bytes(),0);
        pool.publish_batch(b,vec![output()]).unwrap();
        pool.publish_cache_batch(b,vec![CachePublication {name:"x".into(),key:"k".into(),aux:None}]).unwrap();
        assert!(pool.share_batch(b,&[ShareTarget {owner:c,names:vec!["x".into()]},
            ShareTarget {owner:a,names:vec!["x".into()]}]).is_err());
        assert!(pool.acquire(c,"x").is_err()); assert!(pool.acquire(a,"x").is_err());
        assert!(pool.handoff(b,a,&["x".into()]).is_err()); assert!(pool.acquire(b,"x").is_ok());
        assert!(pool.query_cache_batch(a,vec![CacheQuery {name:"x".into(),key:"k".into(),preferred_pools:vec![]}]).is_err());
        assert!(!pool.query_cache_batch(a,vec![CacheQuery {name:"x".into(),key:"miss".into(),preferred_pools:vec![]}]).unwrap()[0].hit);
        assert_eq!(pool.release_batch(a,&[last]).unwrap(),vec![false]);
        assert_eq!(pool.used_bytes(),3); assert_eq!(pool.cached_entries(),1);
    }

    #[test]
    fn parent_flag_fences_access_before_cleanup_and_keeps_existing_readers() {
        let pool = pool(); let id = OwnerId { epoch: 1, id: 10 };
        let closed = Arc::new(AtomicBool::new(false)); pool.bind_owner(id, closed.clone()).unwrap();
        let reader = pool.publish_batch(id, vec![output()]).unwrap().pop().unwrap();
        let target = pool.open().unwrap(); assert!(target.id > id.id);
        closed.store(true, Ordering::Release);
        assert!(pool.acquire(id, "x").is_err());
        assert!(pool.publish_batch(id, vec![output()]).is_err());
        assert!(pool.handoff(id, target, &["x".into()]).is_err());
        assert_eq!(reader.bytes(), &[1,2,3]); assert_eq!(pool.used_bytes(), 3);
        pool.close(id).unwrap(); assert_eq!(pool.used_bytes(), 3);
        assert_eq!(reader.bytes(), &[1,2,3]); drop(reader); assert_eq!(pool.used_bytes(), 0);
        assert!(pool.bind_owner(id, closed).is_err());
    }

    #[test]
    fn parent_flag_fences_new_reference_and_cache_operations_but_not_ready_cache() {
        let pool = TmpParams::new(1,TmpLimits {capacity_bytes:8,max_owners:4,max_outputs_per_owner:4,
            max_output_bytes:8,max_cache_entries:2}).unwrap();
        let source = OwnerId {epoch:1,id:10}; let closed = Arc::new(AtomicBool::new(false));
        pool.bind_owner(source,closed.clone()).unwrap(); let target = pool.open().unwrap();
        let binding = pool.publish_batch(source,vec![output()]).unwrap().pop().unwrap().binding;
        let publication = || CachePublication {name:"x".into(),key:"k".into(),aux:None};
        pool.publish_cache_batch(source,vec![publication()]).unwrap();
        closed.store(true,Ordering::Release);
        assert!(pool.release_batch(source,&[binding]).is_err());
        assert!(pool.share_batch(source,&[ShareTarget {owner:target,names:vec!["x".into()]}]).is_err());
        assert!(pool.publish_cache_batch(source,vec![publication()]).is_err());
        assert!(pool.query_cache_batch(source,vec![CacheQuery {name:"late".into(),key:"k".into(),preferred_pools:vec![]}]).is_err());
        pool.close(source).unwrap();
        assert!(pool.query_cache_batch(target,vec![CacheQuery {name:"cached".into(),key:"k".into(),preferred_pools:vec![]}]).unwrap()[0].hit);
        assert_eq!(pool.acquire(target,"cached").unwrap().bytes(),&[1,2,3]);
        assert_eq!(pool.clear_cache(),0);pool.close(target).unwrap();assert_eq!(pool.clear_cache(),1);
        assert_eq!(pool.used_bytes(),0);
    }

    #[test]
    fn concurrent_parent_close_and_handoff_keep_only_live_target_references() {
        for _ in 0..100 {
            let pool = pool(); let source = OwnerId { epoch: 1, id: 1 };
            let closed = Arc::new(AtomicBool::new(false)); pool.bind_owner(source, closed.clone()).unwrap();
            let target = pool.open().unwrap(); pool.publish_batch(source, vec![output()]).unwrap();
            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|threads| {
                threads.spawn(|| { barrier.wait(); closed.store(true, Ordering::Release); pool.close(source).unwrap(); });
                threads.spawn(|| { barrier.wait(); let _ = pool.handoff(source, target, &["x".into()]); });
            });
            assert!(pool.acquire(source, "x").is_err());
            if let Ok(reader) = pool.acquire(target, "x") { assert_eq!(reader.bytes(), &[1,2,3]); }
            pool.close(target).unwrap(); assert_eq!(pool.used_bytes(), 0);
        }
    }

    #[test]
    fn parent_close_racing_publication_never_leaves_unowned_bytes() {
        for _ in 0..100 {
            let pool = pool(); let id = OwnerId { epoch: 1, id: 1 };
            let closed = Arc::new(AtomicBool::new(false)); pool.bind_owner(id, closed.clone()).unwrap();
            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|threads| {
                threads.spawn(|| { barrier.wait(); closed.store(true, Ordering::Release); pool.close(id).unwrap(); });
                threads.spawn(|| { barrier.wait(); let _ = pool.publish_batch(id, vec![output()]); });
            });
            assert!(pool.acquire(id, "x").is_err()); assert_eq!(pool.used_bytes(), 0);
            assert_eq!(pool.active_owners(), 0);
        }
    }
}
impl TmpParams {
    /// Failure-only snapshot of the existing owner table. No counter or second
    /// lifetime authority is maintained, and admission limits stay unchanged.
    fn output_limit_error(&self, owner: &Owner, requested: usize) -> DataFlowError {
        let mut requests = HashMap::<u64, usize>::new();
        let mut unscoped = 0usize;
        let mut cancelled = 0usize;
        for output in owner.outputs.values() {
            if let Some(scope) = &output.request {
                *requests.entry(scope.request()).or_default() += 1;
                if scope.check().is_err() { cancelled += 1; }
            } else { unscoped += 1; }
        }
        let request_count = requests.len();
        let mut largest = requests.into_iter().collect::<Vec<_>>();
        largest.sort_unstable_by(|a,b|b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        largest.truncate(8);
        // Failure-only bounded names identify which real allocation family is
        // retained. Do not infer ownership from names or change admission.
        let mut sample_names=owner.outputs.keys().collect::<Vec<_>>();
        sample_names.sort_unstable();sample_names.truncate(8);
        DataFlowError::Exhausted(format!(
            "temporary output count: live={} requested={} limit={} request_count={} unscoped={} cancelled={} largest_requests={:?} sample_names={:?}",
            owner.outputs.len(), requested, self.limits.max_outputs_per_owner,
            request_count, unscoped, cancelled, largest, sample_names))
    }

    pub fn new(epoch: u64, limits: TmpLimits) -> Result<Self> {
        limits.validate()?;
        if epoch == 0 { return Err(DataFlowError::Invalid("zero temporary epoch".into())); }
        Ok(Self {
            epoch,
            next: AtomicU64::new(1),
            limits,
            owners: RwLock::new(HashMap::new()),
            used: Arc::new(Mutex::new(0)),
            cache: Mutex::new(super::cache::Cache::default()),
            demotion_notifier: Mutex::new(None),
        })
    }
    pub fn set_demotion_notifier(&self, notifier: Option<Arc<dyn Fn(Vec<(String, String)>) + Send + Sync>>) {
        *self.demotion_notifier.lock() = notifier;
    }
    pub fn open(&self) -> Result<OwnerId> {
        let mut owners = self.owners.write();
        if owners.len() >= self.limits.max_owners { return Err(DataFlowError::Exhausted("temporary owner limit".into())); }
        let id = self.next.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| DataFlowError::Exhausted("temporary owner sequence".into()))?;
        owners.insert(id, Arc::new(Mutex::new(Owner::default())));
        Ok(OwnerId {epoch: self.epoch, id})
    }
    /// Daemon scope: the shared owner registry is the sole identity issuer.
    /// Standalone open() is not exposed by the daemon's wire protocol.
    pub(crate) fn bind_owner(&self, id: OwnerId, closed: Arc<AtomicBool>) -> Result<()> {
        if id.epoch != self.epoch || id.id == 0 || closed.load(Ordering::Acquire) {
            return Err(DataFlowError::Stale("temporary parent scope".into()));
        }
        let mut owners = self.owners.write();
        if owners.contains_key(&id.id) { return Err(DataFlowError::Busy("temporary scope already bound".into())); }
        if owners.len() >= self.limits.max_owners { return Err(DataFlowError::Exhausted("temporary owner limit".into())); }
        let next = id.id.checked_add(1).ok_or_else(|| DataFlowError::Exhausted("temporary owner sequence".into()))?;
        self.next.fetch_max(next, Ordering::Relaxed);
        owners.insert(id.id, Arc::new(Mutex::new(Owner { parent_closed: Some(closed), ..Owner::default() })));
        Ok(())
    }
    fn lookup(&self, id: OwnerId) -> Result<Arc<Mutex<Owner>>> {
        if id.epoch != self.epoch { return Err(DataFlowError::Stale("temporary owner epoch".into())); }
        self.owners.read().get(&id.id).cloned().ok_or_else(|| DataFlowError::Stale("closed or unknown temporary owner".into()))
    }
    fn active(owner: &Owner) -> Result<()> {
        if owner.closed || owner.parent_closed.as_ref().is_some_and(|closed| closed.load(Ordering::Acquire)) {
            Err(DataFlowError::Stale("temporary owner closed".into()))
        } else { Ok(()) }
    }
    /// Validate the complete batch before changing publication or budget.
    pub fn publish_batch(&self, id: OwnerId, outputs: Vec<TmpOutput>) -> Result<Vec<TmpLease>> {
        self.publish_inner(id,None,outputs)
    }
    pub fn publish_request_batch(&self, request: &Arc<RequestScope>, outputs: Vec<TmpOutput>) -> Result<Vec<TmpLease>> {
        self.publish_inner(request.owner(),Some(request),outputs)
    }
    fn publish_inner(&self, id: OwnerId, request: Option<&Arc<RequestScope>>, outputs: Vec<TmpOutput>) -> Result<Vec<TmpLease>> {
        if outputs.is_empty() || outputs.len() > self.limits.max_outputs_per_owner {
            return Err(DataFlowError::Invalid("temporary batch count".into()));
        }
        let mut names = HashSet::new();
        for output in &outputs {
            if output.name.is_empty() || output.name.len() > 512 || output.name.contains('\0') || !names.insert(&output.name)
                || output.bytes.len() > self.limits.max_output_bytes {
                return Err(DataFlowError::Invalid("temporary output name, size or duplicate".into()));
            }
        }
        let (names, bytes): (Vec<_>, Vec<_>) = outputs.into_iter().map(|o| (o.name, o.bytes)).unzip();
        let scope = self.lookup(id)?;
        { let owner=scope.lock(); self.admit_names(&owner, &names)?; Self::check_request(request)?; }
        let total = bytes.iter().try_fold(0usize,|n,b|n.checked_add(b.len()))
            .filter(|n|*n <= self.limits.capacity_bytes)
            .ok_or_else(||DataFlowError::Exhausted("temporary batch byte budget".into()))?;
        self.reclaim_for(total);
        // Allocation/copy and cache victim destruction run outside owner locks.
        let leases = BufferLease::batch(bytes, &self.used, self.limits.capacity_bytes)?
            .iter().map(|lease|lease.for_request(request)).collect::<Result<Vec<_>>>()?;
        let mut owner = scope.lock(); self.admit_names(&owner, &names)?;
        Self::check_request(request)?;
        Self::check_generations(&owner, names.len())?;
        Ok(names.into_iter().zip(leases).map(|(name, lease)| {
            let binding = Self::install(&mut owner, id, name, lease.clone(),request.cloned());
            TmpLease { binding, lease }
        }).collect())
    }
    pub fn acquire(&self, id: OwnerId, name: &str) -> Result<TmpLease> {
        let owner = self.lookup(id)?; let owner = owner.lock(); Self::active(&owner)?;
        let output=owner.outputs.get(name).ok_or_else(|| DataFlowError::NotFound(format!("temporary output owner={id:?} name={name:?}")))?;
        output.check()?; Ok(TmpLease {binding:output.binding(id,name),lease:output.lease.clone()})
    }
    /// Permanent close; late publishers cannot resurrect a released request.
    pub fn close(&self, id: OwnerId) -> Result<()> {
        let owner = self.lookup(id)?;
        let retired = { let mut state = owner.lock();
            // Parent close is precisely why this cleanup runs. Do not reject
            // it just because the shared admission flag is already closed.
            if state.closed { return Err(DataFlowError::Stale("temporary owner closed".into())); }
            state.closed = true; std::mem::take(&mut state.outputs) };
        self.owners.write().remove(&id.id);
        drop(retired);
        Ok(())
    }
    pub fn used_bytes(&self) -> usize { *self.used.lock() }
    pub fn capacity_bytes(&self) -> usize { self.limits.capacity_bytes }
    pub fn available_bytes(&self) -> usize {
        self.limits.capacity_bytes.saturating_sub(*self.used.lock())
    }
    pub fn active_owners(&self) -> usize { self.owners.read().len() }
}

#[cfg(test)]
mod output_budget_tests {
    use super::*;
    #[test]
    fn concurrent_request_reference_budget_preserves_byte_and_release_ownership() {
        for limit in [4096,16384] {
            let store=TmpParams::new(1,TmpLimits {capacity_bytes:10000,max_owners:4,
                max_outputs_per_owner:limit,max_output_bytes:10000,max_cache_entries:0}).unwrap();
            let owner=store.open().unwrap();let mut scopes=Vec::new();let mut held=None;
            for request in 1..=32 {
                let scope=Arc::new(RequestScope::new(owner,request,Arc::new(AtomicBool::new(false))));
                let result=store.publish_request_batch(&scope,(0..264).map(|i|TmpOutput {name:format!("request{request}_n{i}"),bytes:vec![1]}).collect());
                if limit==4096 && request==16 {
                    assert!(matches!(result,Err(DataFlowError::Exhausted(_))));
                    assert_eq!(store.lookup(owner).unwrap().lock().outputs.len(),15*264);
                    break;
                }
                let mut leases=result.unwrap();if held.is_none(){held=Some(leases.remove(0));}
                scopes.push(scope);
            }
            if limit==16384 {assert_eq!(scopes.len(),32);assert_eq!(store.used_bytes(),32*264);}
            for scope in &scopes {scope.cancel();assert_eq!(store.release_request(owner,scope.request()).unwrap(),264);}
            assert_eq!(store.lookup(owner).unwrap().lock().outputs.len(),0);
            assert_eq!(store.used_bytes(),1,"physical reader still owns its original byte");
            drop(held);assert_eq!(store.used_bytes(),0);
        }
        for limit in [0,65537] {
            assert!(TmpParams::new(1,TmpLimits {capacity_bytes:1,max_owners:1,max_outputs_per_owner:limit,max_output_bytes:1,max_cache_entries:0}).is_err());
        }
    }
}
