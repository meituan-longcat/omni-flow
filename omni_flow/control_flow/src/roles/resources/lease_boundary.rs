//! Request-key ownership of Role GP leases at native initializer/finalizer edges.
//! This ledger is independent from media generations and physical MM releases.
use super::lease::{
    Flight, GroupTask, LeaseBackendFactory, LeaseSpec, SessionLeaseCoordinator, SessionLeaseGroup,
};
use crate::protocol::RequestKey;
use crate::support::promise::Promise;
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, Weak,
};

pub struct RoleLeaseEntry {
    pub request: RequestKey,
    factory: Arc<dyn LeaseBackendFactory>,
    owner: Weak<Inner>,
    ready: Arc<Flight<SessionLeaseGroup>>,
    closed: Arc<Flight>,
    closing: AtomicBool,
    quarantine: Mutex<Option<String>>,
    close_task: Mutex<Option<Arc<GroupTask>>>,
}
impl RoleLeaseEntry {
    pub fn factory_id(&self) -> usize {
        Arc::as_ptr(&self.factory) as *const () as usize
    }
    pub fn factory(&self) -> Arc<dyn LeaseBackendFactory> {
        self.factory.clone()
    }
    pub async fn acquired(&self) -> Result<()> {
        let group = self
            .ready
            .wait()
            .await
            .ok_or_else(|| Error::Runtime("Role lease preparation stopped".into()))??;
        group
            .acquired()
            .await
            .ok_or_else(|| Error::Runtime("Role lease acquisition stopped".into()))?
    }

}
#[derive(Default)]
struct State { leases: HashMap<RequestKey, Arc<RoleLeaseEntry>>, native_scopes: HashMap<RequestKey, usize> }
struct Inner {
    state: Mutex<State>,
    manager: SessionLeaseCoordinator,
}
#[derive(Clone)]
pub struct RoleLeaseBoundary {
    inner: Arc<Inner>,
    native_only: bool,
}
pub struct NativeLeaseScope { owner: Arc<Inner>, request: RequestKey }
impl Drop for NativeLeaseScope {
    fn drop(&mut self) {
        let mut state = self.owner.state.lock().unwrap();
        if let Some(count) = state.native_scopes.get_mut(&self.request) {
            *count -= 1;
            if *count == 0 { state.native_scopes.remove(&self.request); }
        }
    }
}
impl RoleLeaseBoundary {
    pub fn native_snapshot(&self) -> Result<Self> { Ok(Self { inner: self.inner.clone(), native_only: true }) }
    pub fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        if self.native_only { omni_native_runtime::service_abi::ExecutionContract::NATIVE }
        else { omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED }
    }
    pub fn native_scope(&self, request: &RequestKey) -> Result<NativeLeaseScope> {
        let entry = {
            let mut state = self.inner.state.lock().unwrap();
            *state.native_scopes.entry(request.clone()).or_default() += 1;
            state.leases.get(request).cloned()
        };
        let guard = NativeLeaseScope { owner: self.inner.clone(), request: request.clone() };
        if let Some(entry) = entry { entry.factory.execution_contract().require_native_framework("native GP lease scope", false).map_err(Error::Protocol)?; }
        Ok(guard)
    }
    pub fn is_native_scope(&self, request: &RequestKey) -> bool {
        self.inner.state.lock().unwrap().native_scopes.contains_key(request)
    }
    pub fn validate_native_request(&self, request: &RequestKey) -> Result<()> {
        if let Some(entry) = self.get(request) {
            entry.factory.execution_contract().require_native_framework("native GP lease cleanup", false).map_err(Error::Protocol)?;
        }
        Ok(())
    }
    pub fn new() -> Result<Self> {
        Ok(Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State::default()),
                manager: SessionLeaseCoordinator::new()?,
            }),
            native_only: false,
        })
    }
    pub fn prepare(
        &self,
        request: RequestKey,
        specs: Vec<LeaseSpec>,
        factory: Arc<dyn LeaseBackendFactory>,
    ) -> Result<Arc<RoleLeaseEntry>> {
        if specs.iter().any(|spec| spec.request != request) {
            return Err(Error::Runtime(
                "Role lease specification belongs to another request".into(),
            ));
        }
        let effects = factory.execution_contract();
        let entry = loop {
            let mut state = self.inner.state.lock().unwrap();
            let require_native = self.native_only || state.native_scopes.contains_key(&request);
            if require_native {
                effects.require_native_framework("native GP lease factory", false).map_err(Error::Protocol)?;
            }
            let leases = &mut state.leases;
            if let Some(entry) = leases.get(&request) {
                let entry = entry.clone();
                drop(state);
                if require_native {
                    // The returned entry keeps its original factory, regardless
                    // of which factory this caller supplied. Providers may
                    // reenter the boundary, so validate outside its ledger lock
                    // and confirm that the same entry is still current.
                    let actual = entry.factory.execution_contract();
                    let state = self.inner.state.lock().unwrap();
                    if !state.leases.get(&request).is_some_and(|current| Arc::ptr_eq(current, &entry)) {
                        drop(state);
                        continue;
                    }
                    actual.require_native_framework("existing native GP lease factory", false)
                        .map_err(Error::Protocol)?;
                }
                return Ok(entry);
            }
            let entry = Arc::new(RoleLeaseEntry {
                request: request.clone(),
                factory: factory.clone(),
                owner: Arc::downgrade(&self.inner),
                ready: Flight::new(),
                closed: Flight::new(),
                closing: AtomicBool::new(false),
                quarantine: Mutex::new(None),
                close_task: Mutex::new(None),
            });
            leases.insert(request.clone(), entry.clone());
            break entry;
        };
        // The reservation precedes callbacks and no callback holds the ledger
        // lock. Concurrent first DATA/bootstrap handlers share this one owner.
        let group = self.inner.manager.begin_group(specs, factory);
        entry.ready.complete(Ok(group));
        Ok(entry)
    }
    pub fn get(&self, request: &RequestKey) -> Option<Arc<RoleLeaseEntry>> {
        self.inner.state.lock().unwrap().leases.get(request).cloned()
    }
    pub fn finish_entry(&self, entry: &Arc<RoleLeaseEntry>) -> Promise<Result<()>> {
        if self.native_only {
            if let Err(error) = entry.factory.execution_contract().require_native_framework("native GP lease cleanup", false) {
                let rejected = Flight::new(); rejected.complete(Err(Error::Protocol(error))); return rejected.wait();
            }
        }
        if !entry.owner.ptr_eq(&Arc::downgrade(&self.inner)) {
            let rejected = Flight::new();
            rejected.complete(Err(Error::Runtime(
                "GP lease entry belongs to another Role boundary".into(),
            )));
            return rejected.wait();
        }
        if let Some(reason) = entry.quarantine.lock().unwrap().clone() {
            let rejected = Flight::new();
            rejected.complete(Err(Error::Runtime(format!(
                "global parameter lease quarantined: {reason}"
            ))));
            return rejected.wait();
        }
        if !entry.closing.swap(true, Ordering::AcqRel) {
            let entry_for_task = entry.clone();
            let boundary = Arc::downgrade(&self.inner);
            let task = GroupTask::spawn(async move {
                let result = match entry_for_task.ready.wait().await {
                    Some(Ok(group)) => group.finish().await.unwrap_or_else(|| {
                        Err(Error::Runtime("Role lease finalizer stopped".into()))
                    }),
                    Some(Err(error)) => Err(error),
                    None => Err(Error::Runtime("Role lease preparation stopped".into())),
                };
                if let Some(boundary) = boundary.upgrade() {
                    let mut state = boundary.state.lock().unwrap();
                    let leases = &mut state.leases;
                    if leases
                        .get(&entry_for_task.request)
                        .is_some_and(|current| Arc::ptr_eq(current, &entry_for_task))
                    {
                        leases.remove(&entry_for_task.request);
                    }
                }
                // Completion is published after the logical request owner and
                // physical lease counts have both been retired.
                entry_for_task.closed.complete(result);
            });
            *entry.close_task.lock().unwrap() = Some(task);
        }
        entry.closed.wait()
    }
    pub fn finish(&self, request: &RequestKey) -> Promise<Result<()>> {
        if let Some(entry) = self.get(request) {
            return self.finish_entry(&entry);
        }
        let done = Flight::new();
        done.complete(Ok(()));
        done.wait()
    }
    pub fn quarantine(&self, request: &RequestKey, reason: String) {
        if let Some(entry) = self.get(request) {
            *entry.quarantine.lock().unwrap() = Some(reason);
        }
    }
    pub fn active_count(&self) -> usize {
        self.inner.state.lock().unwrap().leases.len()
    }
    pub fn physical_count(&self) -> usize {
        self.inner.manager.active_count()
    }
}

#[cfg(test)]
mod native_scope_tests {
    use super::*;
    use omni_native_runtime::service_abi::ExecutionContract;
    use std::sync::atomic::AtomicUsize;
    struct UnknownFactory;
    impl LeaseBackendFactory for UnknownFactory {
        fn prepare(&self,_:&LeaseSpec)->Result<Arc<dyn super::super::lease::LeaseBackend>> {unreachable!()}
    }
    struct NativeFactory {
        owner: Weak<Inner>,
        contracts: AtomicUsize,
        rebind: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    }
    impl NativeFactory {
        fn new(owner: &RoleLeaseBoundary) -> Arc<Self> {
            Arc::new(Self {owner: Arc::downgrade(&owner.inner), contracts: AtomicUsize::new(0), rebind: Mutex::new(None)})
        }
    }
    impl LeaseBackendFactory for NativeFactory {
        fn execution_contract(&self) -> ExecutionContract {
            self.contracts.fetch_add(1, Ordering::SeqCst);
            // Providers can inspect/reenter their original owner. This must
            // never execute while prepare holds the same ledger lock.
            if let Some(owner) = self.owner.upgrade() { drop(owner.state.lock().unwrap()); }
            let rebind = self.rebind.lock().unwrap().take();
            if let Some(rebind) = rebind { rebind(); }
            ExecutionContract::NATIVE
        }
        fn prepare(&self,_:&LeaseSpec)->Result<Arc<dyn super::super::lease::LeaseBackend>> {unreachable!()}
    }
    fn finish(owner: &RoleLeaseBoundary, request: &RequestKey) {
        crate::support::task::block_on(owner.finish(request)).unwrap().unwrap();
        assert_eq!(owner.active_count(), 0);
        assert_eq!(owner.physical_count(), 0);
    }
    #[test]
    fn native_prepare_rejects_existing_unknown_factory_without_replacing_or_releasing_it() {
        let owner = RoleLeaseBoundary::new().unwrap();
        let request = RequestKey::new("native-lease", "existing-unknown").unwrap();
        let original = owner.prepare(request.clone(), vec![], Arc::new(UnknownFactory)).unwrap();
        let native = owner.native_snapshot().unwrap();
        let error = native.prepare(request.clone(), vec![], NativeFactory::new(&owner)).err().unwrap();
        assert!(error.to_string().contains("existing native GP lease factory"));
        assert!(Arc::ptr_eq(&owner.get(&request).unwrap(), &original));
        assert_eq!(owner.active_count(), 1);
        finish(&owner, &request);
    }
    #[test]
    fn native_prepare_reuses_actual_native_factory_with_reentrant_contract_and_single_cleanup() {
        let owner = RoleLeaseBoundary::new().unwrap();
        let request = RequestKey::new("native-lease", "existing-native").unwrap();
        let factory = NativeFactory::new(&owner);
        let original = owner.prepare(request.clone(), vec![], factory.clone()).unwrap();
        let native = owner.native_snapshot().unwrap();
        let reused = native.prepare(request.clone(), vec![], NativeFactory::new(&owner)).unwrap();
        assert!(Arc::ptr_eq(&original, &reused));
        assert_eq!(factory.contracts.load(Ordering::SeqCst), 2);
        assert_eq!(native.active_count(), 1);
        finish(&native, &request);
        finish(&owner, &request);
    }
    #[test]
    fn native_prepare_revalidates_entry_replaced_during_provider_contract_call() {
        let owner = RoleLeaseBoundary::new().unwrap();
        let request = RequestKey::new("native-lease", "replaced-entry").unwrap();
        let factory = NativeFactory::new(&owner);
        let original = owner.prepare(request.clone(), vec![], factory.clone()).unwrap();
        let (rebind_owner, rebind_request) = (owner.clone(), request.clone());
        *factory.rebind.lock().unwrap() = Some(Box::new(move || {
            finish(&rebind_owner, &rebind_request);
            rebind_owner.prepare(rebind_request, vec![], Arc::new(UnknownFactory)).unwrap();
        }));
        let native = owner.native_snapshot().unwrap();
        assert!(native.prepare(request.clone(), vec![], NativeFactory::new(&owner)).is_err());
        assert!(!Arc::ptr_eq(&owner.get(&request).unwrap(), &original));
        assert_eq!(owner.active_count(), 1);
        finish(&owner, &request);
    }
    #[test]
    fn native_lease_scope_rejects_late_ordinary_factories_and_rolls_back_failed_validation() {
        let owner=RoleLeaseBoundary::new().unwrap();let view=owner.native_snapshot().unwrap();
        assert!(Arc::ptr_eq(&owner.inner,&view.inner));
        let request=RequestKey::new("lease-native","late").unwrap();
        let guard=view.native_scope(&request).unwrap();
        assert!(owner.prepare(request.clone(),vec![],Arc::new(UnknownFactory)).is_err());
        assert!(owner.get(&request).is_none());
        drop(guard);
        owner.prepare(request.clone(),vec![],Arc::new(UnknownFactory)).unwrap();
        assert!(view.native_scope(&request).is_err());
        assert!(!owner.is_native_scope(&request));
        assert!(owner.get(&request).is_some(),"failed export must retain the ordinary lease owner");
    }
}
