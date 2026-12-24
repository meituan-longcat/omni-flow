use super::{mapped::MappedWeight, WeightKey, WeightSpec, WeightLimits, LoadToken, LoadTicket, WeightStatus};
use crate::{lifecycle::OwnerToken, types::{DataFlowError, Result}};
use parking_lot::Mutex;
use std::{collections::{HashMap, HashSet}, sync::{Arc, atomic::{AtomicBool, AtomicUsize, Ordering}}};

struct Charge { bytes: usize, used: Arc<AtomicUsize> }
impl Drop for Charge { fn drop(&mut self) { self.used.fetch_sub(self.bytes, Ordering::AcqRel); } }
pub struct WeightLease { storage: MappedWeight, spec: WeightSpec, _charge: Arc<Charge> }
impl WeightLease {
    pub fn bytes(&self) -> &[u8] { self.storage.bytes() }
    pub fn spec(&self) -> &WeightSpec { &self.spec }
}
enum Entry {
    Loading { spec: WeightSpec, ticket: LoadTicket, charge: Arc<Charge>, writing: bool },
    Ready(Arc<WeightLease>),
}
struct Loader { token: LoadToken, owner: Option<OwnerToken>, loading: HashSet<WeightKey> }
struct State {
    next: u64, loader: Option<Loader>, owners: HashMap<OwnerToken, Arc<AtomicBool>>,
    entries: HashMap<WeightKey, Entry>, retired: HashSet<(String, String)>,
    tensor_loaders: HashMap<tensor::LoaderDomain,tensor::TensorLoader>,
    tensors: HashMap<super::TensorWeightKey,tensor::Entry>,
    tensor_readers: HashMap<super::TensorWeightKey, HashSet<OwnerToken>>,
    owner_tensors: HashMap<OwnerToken, HashSet<super::TensorWeightKey>>,
}
/// One CPU loader domain. Registry lock protects metadata only; memfd creation,
/// byte copy, sealing and deallocation occur outside it. No blocking waiters.
pub struct WeightShare { epoch: u64, limits: WeightLimits, state: Mutex<State>, used: Arc<AtomicUsize>, tensor_quarantine:Arc<Mutex<Vec<Arc<Charge>>>> }
impl WeightShare {
    pub fn new(epoch: u64, limits: WeightLimits) -> Result<Self> {
        limits.validate()?;
        if epoch == 0 { return Err(DataFlowError::Invalid("zero weight epoch".into())); }
        Ok(Self { epoch, limits, state: Mutex::new(State {next: 1, loader: None, owners: HashMap::new(), entries: HashMap::new(), retired: HashSet::new(),tensor_loaders:HashMap::new(),tensors:HashMap::new(),tensor_readers:HashMap::new(),owner_tensors:HashMap::new()}), used: Arc::new(AtomicUsize::new(0)),tensor_quarantine:Arc::default() })
    }
    fn sequence(state: &mut State) -> Result<u64> {
        let value = state.next;
        state.next = value.checked_add(1).ok_or_else(|| DataFlowError::Exhausted("weight sequence".into()))?;
        Ok(value)
    }
    fn authorize(state: &State, token: LoadToken) -> Result<()> {
        let loader = state.loader.as_ref().filter(|loader| loader.token == token)
            .ok_or_else(|| DataFlowError::Stale("weight loader authority".into()))?;
        if let Some(owner) = loader.owner { Self::active_owner(state, owner)?; }
        Ok(())
    }
    fn active_owner(state: &State, owner: OwnerToken) -> Result<()> {
        if !state.owners.get(&owner).is_some_and(|closed| !closed.load(Ordering::Acquire)) {
            return Err(DataFlowError::Stale("weight owner closed or unknown".into()));
        }
        Ok(())
    }
    /// Bound only by the shared daemon owner registry, before its greeting.
    pub(crate) fn bind_owner(&self, owner: OwnerToken, closed: Arc<AtomicBool>) -> Result<()> {
        let mut state = self.state.lock();
        if owner.epoch != self.epoch || owner.id == 0 || closed.load(Ordering::Acquire) {
            return Err(DataFlowError::Stale("weight parent scope".into()));
        }
        if state.owners.contains_key(&owner) { return Err(DataFlowError::Busy("weight scope already bound".into())); }
        state.owners.insert(owner, closed); Ok(())
    }
    /// Revoke only this owner's unfinished loads; Ready weights live with MM.
    /// An in-flight CPU writer retains its charge until it has stopped using
    /// the backing. Its final authorize check prevents late publication.
    pub(crate) fn close_owner(&self, owner: OwnerToken) {
        let mut state = self.state.lock();
        let Some(closed) = state.owners.remove(&owner) else { return; };
        closed.store(true, Ordering::Release);
        let retired = if state.loader.as_ref().is_some_and(|loader| loader.owner == Some(owner)) {
            let loader = state.loader.take().unwrap();
            loader.loading.into_iter().filter_map(|key| state.entries.remove(&key)).collect::<Vec<_>>()
        } else { Vec::new() };
        let locations=state.tensor_loaders.iter().filter(|(_,l)|l.owner==owner).map(|(p,_)|p.clone()).collect::<Vec<_>>();
        let mut tensor_retired=Vec::new();
        for location in locations {
            let loader=state.tensor_loaders.remove(&location).unwrap();
            for key in loader.loading {if let Some(entry)=state.tensors.remove(&key) {tensor_retired.push(entry);}}
        }
        if let Some(bound_keys) = state.owner_tensors.remove(&owner) {
            for key in bound_keys {
                let empty = match state.tensor_readers.get_mut(&key) {
                    Some(readers) => { readers.remove(&owner); readers.is_empty() },
                    None => false,
                };
                if empty { state.tensor_readers.remove(&key); }
            }
        }
        drop(state); drop(retired);drop(tensor_retired);
    }
    /// Standalone library domain. The daemon only exposes the owner-bound form.
    pub fn try_load_lock(&self) -> Result<LoadToken> {
        self.acquire_loader(None)
    }
    pub(crate) fn try_load_lock_for(&self, owner: OwnerToken) -> Result<LoadToken> {
        self.acquire_loader(Some(owner))
    }
    fn acquire_loader(&self, owner: Option<OwnerToken>) -> Result<LoadToken> {
        let mut state = self.state.lock();
        if let Some(owner) = owner { Self::active_owner(&state, owner)?; }
        if let Some(loader) = &state.loader {
            // Owner-bound acquire may have lost its ordinary RPC response.
            // Re-read the same authority, without a new attempt or reservation.
            if owner.is_some() && loader.owner == owner { return Ok(loader.token); }
            return Err(DataFlowError::Busy("CPU weight loader held".into()));
        }
        let token = LoadToken {epoch: self.epoch, sequence: Self::sequence(&mut state)?};
        state.loader = Some(Loader { token, owner, loading: HashSet::new() }); Ok(token)
    }
    pub fn release_load_lock(&self, token: LoadToken) -> Result<()> {
        let mut state = self.state.lock(); Self::authorize(&state, token)?;
        if !state.loader.as_ref().unwrap().loading.is_empty() {
            return Err(DataFlowError::Busy("finish or abort loading weights before release".into()));
        }
        state.loader = None; Ok(())
    }
    /// Reserve once; followers query status without blocking server workers.
    pub fn begin(&self, token: LoadToken, key: WeightKey, spec: WeightSpec) -> Result<LoadTicket> {
        key.validate()?; let bytes = spec.byte_len()?;
        let reserved = MappedWeight::reservation_bytes(bytes)?;
        if bytes > self.limits.max_weight_bytes { return Err(DataFlowError::Exhausted("weight size limit".into())); }
        let mut state = self.state.lock(); Self::authorize(&state, token)?;
        if state.retired.contains(&(key.model.clone(), key.revision.clone())) {
            return Err(DataFlowError::Stale("weight revision already retired".into()));
        }
        if state.entries.contains_key(&key) { return Err(DataFlowError::Busy("weight already exists; query status".into())); }
        if state.entries.len() >= self.limits.max_weights { return Err(DataFlowError::Exhausted("weight count limit".into())); }
        let ticket = LoadTicket {loader: token, generation: Self::sequence(&mut state)?};
        self.used.try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(reserved).filter(|n| *n <= self.limits.capacity_bytes))
            .map_err(|_| DataFlowError::Exhausted("weight byte budget".into()))?;
        let charge = Arc::new(Charge {bytes: reserved, used: self.used.clone()});
        state.loader.as_mut().unwrap().loading.insert(key.clone());
        state.entries.insert(key, Entry::Loading {spec, ticket, charge, writing: false}); Ok(ticket)
    }
    pub fn status(&self, key: &WeightKey, expected: &WeightSpec) -> Result<WeightStatus> {
        let state = self.state.lock();
        let entry = state.entries.get(key).ok_or_else(|| DataFlowError::NotFound("weight".into()))?;
        let (spec, ready) = match entry { Entry::Loading {spec,..} => (spec,false), Entry::Ready(lease) => (&lease.spec,true) };
        if spec != expected { return Err(DataFlowError::Stale("weight dtype/shape mismatch".into())); }
        Ok(if ready { WeightStatus::Ready {spec: spec.clone()} } else { WeightStatus::Loading {spec: spec.clone()} })
    }
    /// No caller-controlled ready flag: actual bytes must be sealed first.
    pub fn commit(&self, key: &WeightKey, ticket: LoadTicket, bytes: &[u8]) -> Result<Arc<WeightLease>> {
        self.commit_with(key, ticket, bytes, MappedWeight::from_bytes)
    }
    fn commit_with(&self, key: &WeightKey, ticket: LoadTicket, bytes: &[u8], make: impl FnOnce(&[u8]) -> Result<MappedWeight>) -> Result<Arc<WeightLease>> {
        let (spec, charge) = {
            let mut state = self.state.lock(); Self::authorize(&state, ticket.loader)?;
            match state.entries.get_mut(key) {
                Some(Entry::Loading {spec, ticket: actual, charge, writing}) if *actual == ticket && bytes.len() == spec.byte_len()? && !*writing => {
                    *writing = true; (spec.clone(), charge.clone())
                },
                _ => return Err(DataFlowError::Stale("weight commit ticket or length".into())),
            }
        };
        let storage = match make(bytes) {
            Ok(storage) => storage,
            Err(error) => {
                if let Some(Entry::Loading {ticket: actual, writing, ..}) = self.state.lock().entries.get_mut(key) {
                    if *actual == ticket { *writing = false; }
                }
                return Err(error);
            }
        };
        let lease = Arc::new(WeightLease {storage, spec, _charge: charge});
        let mut state = self.state.lock();
        if Self::authorize(&state, ticket.loader).is_err() || !matches!(state.entries.get(key), Some(Entry::Loading {ticket: actual,..}) if *actual == ticket) {
            drop(state); drop(lease); return Err(DataFlowError::Stale("weight load aborted during commit".into()));
        }
        state.loader.as_mut().unwrap().loading.remove(key);
        state.entries.insert(key.clone(), Entry::Ready(lease.clone())); Ok(lease)
    }
    pub fn acquire(&self, key: &WeightKey, expected: &WeightSpec) -> Result<Arc<WeightLease>> {
        let state = self.state.lock();
        match state.entries.get(key) {
            Some(Entry::Ready(lease)) if &lease.spec == expected => Ok(lease.clone()),
            Some(Entry::Ready(_)) => Err(DataFlowError::Stale("weight dtype/shape mismatch".into())),
            Some(Entry::Loading {..}) => Err(DataFlowError::Busy("weight still loading".into())),
            None => Err(DataFlowError::NotFound("weight".into())),
        }
    }
    /// Abort one exact attempt; late completion cannot publish into a new attempt.
    pub fn abort(&self, key: &WeightKey, ticket: LoadTicket) -> Result<()> {
        let mut state = self.state.lock(); Self::authorize(&state, ticket.loader)?;
        if matches!(state.entries.get(key), Some(Entry::Loading {ticket: actual, writing: true, ..}) if *actual == ticket) {
            return Err(DataFlowError::Busy("weight commit in progress".into()));
        }
        if !matches!(state.entries.get(key), Some(Entry::Loading {ticket: actual,..}) if *actual == ticket) {
            return Err(DataFlowError::Stale("weight abort ticket".into()));
        }
        state.loader.as_mut().unwrap().loading.remove(key);
        let retired = state.entries.remove(key); drop(state); drop(retired); Ok(())
    }
    pub fn retire_revision(&self, token: LoadToken, model: &str, revision: &str) -> Result<usize> {
        let mut state = self.state.lock(); Self::authorize(&state, token)?;
        let keys: Vec<_> = state.entries.keys().filter(|k| k.model == model && k.revision == revision).cloned().collect();
        let tensor_keys: Vec<_> = state.tensors.keys().filter(|k| k.key.model == model && k.key.revision == revision).cloned().collect();
        if keys.iter().any(|k| matches!(state.entries.get(k), Some(Entry::Loading {..}))) {
            return Err(DataFlowError::Busy("revision contains loading weights".into()));
        }
        if tensor_keys.iter().any(|k| matches!(state.tensors.get(k), Some(tensor::Entry::Loading {..}))) {
            return Err(DataFlowError::Busy("revision contains loading tensor weights".into()));
        }
        if !keys.is_empty() || !tensor_keys.is_empty() {
            if state.retired.len() >= self.limits.max_weights { return Err(DataFlowError::Exhausted("retired weight revision limit".into())); }
            state.retired.insert((model.into(), revision.into()));
        }
        let retired: Vec<_> = keys.iter().map(|k| state.entries.remove(k).unwrap()).collect();
        let retired_tensors: Vec<_> = tensor_keys.iter().map(|k| state.tensors.remove(k).unwrap()).collect();
        let count = keys.len() + tensor_keys.len();
        drop(state); drop(retired); drop(retired_tensors); Ok(count)
    }
    pub fn used_bytes(&self) -> usize { self.used.load(Ordering::Acquire) }
    pub fn active(&self) -> bool { let state = self.state.lock(); state.loader.is_some() || !state.entries.is_empty() || !state.tensor_loaders.is_empty() || !state.tensors.is_empty() }
}

#[path = "tensor.rs"]
pub(super) mod tensor;

#[cfg(test)]
#[path = "registry_tests.rs"]
mod tests;
