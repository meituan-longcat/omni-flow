//! Current local session resources. Schema adapters provide projections; this
//! shared layer owns confirmation, borrowing, capacity and idle reclamation.
use crate::{global_param::{replicas::ReplicaStore,sessions::{SessionStore,SessionLimits,SessionToken,SessionResources}},
    lifecycle::RequestScope,types::{DataFlowError,Result}};
use parking_lot::Mutex;
use std::{collections::BTreeMap,sync::Arc};

struct Entry<T> {users:crate::global_param::sessions::SessionHolders,token:SessionToken,local:u64,visible:Option<u64>,building:bool,data:Option<Arc<T>>}
pub struct SessionCache<T> {store:SessionStore,entries:Mutex<BTreeMap<String,Entry<T>>>,cursor:Mutex<Option<String>>}
fn cache_key(parameter:&str,name:&str)->String {
    serde_json::to_string(&(parameter,name)).expect("session identity serialization")
}
pub(crate) struct PreparedSession<T> {pub resources:Arc<SessionResources>,pub prior:Option<Arc<T>>,cache:Arc<SessionCache<T>>,name:String,finished:bool}
impl<T> PreparedSession<T> {
    pub fn confirm(mut self,version:u64) {self.cache.finish(&self.name,Some(version));self.finished=true;}
    pub fn confirm_data(mut self,version:u64,data:Arc<T>) {
        self.cache.set_data(&self.name,data);self.cache.finish(&self.name,Some(version));self.finished=true;
    }
}
impl<T> Drop for PreparedSession<T> {fn drop(&mut self) {if !self.finished {self.cache.finish(&self.name,None);}}}
impl<T> SessionCache<T> {
    pub fn new(epoch:u64,limits:SessionLimits,replicas:Arc<ReplicaStore>)->Result<Self> {
        Ok(Self {store:SessionStore::new(epoch,limits,replicas)?,entries:Mutex::new(BTreeMap::new()),cursor:Mutex::new(None)})
    }
    pub fn retained_bytes(&self)->usize {self.store.retained_bytes()}
    pub fn retained_pages(&self)->usize {self.store.retained_pages()}
    pub fn retention_stats(&self)->serde_json::Value {serde_json::json!({"cached_sessions":self.entries.lock().len(),"retained_sessions":self.store.retained_sessions(),"operation_views":self.store.operation_views(),"unique_session_replica_refs":self.store.retained_pages()-self.store.publication_pages()})}
    pub fn publication_pages(&self)->usize {self.store.publication_pages()}
    pub fn waiting_publication_pages(&self)->usize {self.store.waiting_publication_pages()}
    pub(crate) fn prepare_with(self:&Arc<Self>,parameter:&str,name:&str,expected:u64,scope:Arc<RequestScope>,
        complete:bool,apply:impl FnOnce(&SessionStore,SessionToken,u64)->Result<u64>)->Result<PreparedSession<T>> {
        let session_id=name;
        let name=cache_key(parameter,name);
        let (token,local,prior_visible,created)={
            let mut entries=self.entries.lock();
            if let Some(entry)=entries.get(&name) {
                if entry.building {return Err(DataFlowError::Busy("session state is being built".into()));}
                if entry.visible!=Some(expected) {
                    if !complete {return Err(DataFlowError::Stale("incremental session base version unavailable".into()));}
                    self.store.close(entry.token,entry.local)?;
                    entries.remove(&name);
                }
            }
            let created= !entries.contains_key(&name);
            if created {
                if !complete {return Err(DataFlowError::Stale("incremental session requires a confirmed parent".into()));}
                entries.insert(name.clone(),Entry {users:Default::default(),token:self.store.open_named(parameter,session_id)?,local:0,visible:Some(expected),building:false,data:None});
            }
            let entry=entries.get_mut(&name).unwrap();entry.users.note(&scope)?;
            let prior_visible=entry.visible;entry.building=true;entry.visible=None;
            (entry.token,entry.local,prior_visible,created)
        };
        let capacity_ticket=self.store.capacity.ticket();
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||apply(&self.store,token,local)))
            .unwrap_or_else(|_|Err(DataFlowError::Transfer("session projection unwound".into())));
        let mut entries=self.entries.lock();let entry=entries.get_mut(&name).unwrap();
        match result {
            Ok(version)=>entry.local=version,
            Err(error)=>{
                entry.building=false;
                // The shared store's atomic reservation fails before applying
                // any state change. Keep the confirmed predecessor retryable;
                // never expose an empty newly opened store as that predecessor.
                if matches!(error,DataFlowError::Capacity(_)) {
                    if created {
                        self.store.close(token,local)?;entries.remove(&name);
                        return Err(DataFlowError::DeviceCapacity(capacity_ticket));
                    } else if self.store.session(token).is_ok_and(|session| {
                        let current=session.lock();!current.closed && current.state.number==local
                    }) {
                        entry.visible=prior_visible;
                        return Err(DataFlowError::DeviceCapacity(capacity_ticket));
                    }
                }
                return Err(error);
            }}
        drop(entries);
        match self.store.borrow_current(scope,token) {
            Ok(resources)=> {let prior=self.entries.lock().get(&name).and_then(|e|e.data.clone());Ok(PreparedSession {resources,prior,cache:self.clone(),name,finished:false})},
            Err(error)=>{self.finish(&name,None);Err(error)}}
    }
    /// Install an already validated initial projection through the original
    /// store/version contract. A prior typed publication uses normal rebuild
    /// so schema-specific predecessor checks remain authoritative.
    pub(crate) fn prepare_initial_projection(self:&Arc<Self>,parameter:&str,name:&str,expected:u64,
        scope:Arc<RequestScope>,projection:&Arc<SessionResources>)->Result<Option<PreparedSession<T>>> {
        projection.check(&scope,&self.store.replicas)?;
        let identity=projection.identity()?;let name=cache_key(parameter,name);
        let mut entries=self.entries.lock();
        let Some(entry)=entries.get_mut(&name) else {return Ok(None)};
        if entry.building || entry.data.is_some() || entry.visible!=Some(expected) || entry.token!=identity.session || entry.local!=identity.version {return Ok(None);}
        entry.users.note(&scope)?;
        let resources=self.store.install_projection(entry.token,entry.local,projection)?;
        entry.local=resources.replay_identity().version;entry.visible=None;entry.building=true;
        let prior=entry.data.clone();drop(entries);
        Ok(Some(PreparedSession {resources,prior,cache:self.clone(),name,finished:false}))
    }
    /// A schema adapter supplies its real committed receipt and the exact
    /// prevalidated resources. Cache identity changes return None so callers
    /// can use their ordinary full materialization without reusing stale state.
    pub(crate) fn install_confirmed_projection(&self,parameter:&str,name:&str,expected:u64,version:u64,
        projection:&Arc<SessionResources>,data:Arc<T>)->Result<Option<Arc<SessionResources>>> {
        if version<=expected {return Err(DataFlowError::Invalid("confirmed projection revision must advance".into()));}
        let identity=projection.identity()?;
        let mut entries=self.entries.lock();
        let Some(entry)=entries.get_mut(&cache_key(parameter,name)) else {return Ok(None)};
        if entry.building || entry.visible!=Some(expected) || entry.token!=identity.session || entry.local!=identity.version {
            return Ok(None);
        }
        entry.users.note(projection.scope())?;
        let resources=self.store.install_projection(entry.token,entry.local,projection)?;
        entry.local=resources.replay_identity().version;entry.visible=Some(version);entry.data=Some(data);
        Ok(Some(resources))
    }
    fn finish(&self,name:&str,visible:Option<u64>) {
        if visible.is_none() {
            if let Some(entry)=self.entries.lock().remove(name) {let _=self.store.close(entry.token,entry.local);}
            return;
        }
        if let Some(entry)=self.entries.lock().get_mut(name) {entry.visible=visible;entry.building=false;if visible.is_none() {entry.data=None;}}
    }
    fn set_data(&self,name:&str,data:Arc<T>) {if let Some(entry)=self.entries.lock().get_mut(name) {entry.data=Some(data);}}
    /// A fresh request borrows the confirmed current state; source pages
    /// and metadata are pinned through the original SessionResources contract.
    /// Only a derived value. Callers must compare it with a freshly observed
    /// authoritative revision before using it; this grants no physical access.
    pub(crate) fn confirmed_data(&self,parameter:&str,name:&str)->Option<Arc<T>> {
        let entries=self.entries.lock();let entry=entries.get(&cache_key(parameter,name))?;
        if entry.building || entry.visible.is_none() {return None;}
        entry.data.clone()
    }
    pub fn resources(&self,parameter:&str,name:&str,version:u64,scope:Arc<RequestScope>)->Result<Arc<SessionResources>> {
        let key=cache_key(parameter,name);
        let entries=self.entries.lock();let entry=entries.get(&key).ok_or_else(||DataFlowError::NotFound("session state cache".into()))?;
        if entry.building || entry.visible!=Some(version) {return Err(DataFlowError::Stale("session state cache version".into()));}
        entry.users.note(&scope)?;
        self.store.borrow_current(scope,entry.token)
    }
    pub(crate) fn remember_resources(&self,parameter:&str,name:&str,version:u64,resources:&Arc<SessionResources>)->Result<bool> {
        let entries=self.entries.lock();let Some(entry)=entries.get(&cache_key(parameter,name)) else {return Ok(false)};
        if entry.building || entry.visible!=Some(version) {return Ok(false);}
        if resources.identity()?.session!=entry.token {return Ok(false);}
        self.store.remember_resources(resources)
    }
    pub fn forget(&self,parameter:&str,name:&str)->Result<()> {
        let key=cache_key(parameter,name);
        let mut entries=self.entries.lock();
        if let Some(entry)=entries.get(&key) {
            if entry.building {return Err(DataFlowError::Busy("session state is being built".into()));}
            self.store.close(entry.token,entry.local)?;entries.remove(&key);
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl<T:Send+Sync> crate::global_param::sessions::SessionMaintenance for SessionCache<T> {
    async fn cleanup_idle(&self,metadata:&crate::global_param::metadata::redis::RedisMetadata,endpoint:&str)->Result<usize> {
        use std::ops::Bound::{Excluded,Unbounded};
        // Round-robin a bounded set. Redis subscription checks run outside
        // cache/store locks and failures retain data.
        let selected={
            let entries=self.entries.lock();let mut cursor=self.cursor.lock();
            let mut selected=match cursor.as_ref() {
                Some(last)=>entries.range((Excluded(last.clone()),Unbounded)).take(64).map(|(key,e)|(key.clone(),e.token,e.local)).collect::<Vec<_>>(),
                None=>entries.iter().take(64).map(|(key,e)|(key.clone(),e.token,e.local)).collect()};
            if selected.is_empty() {selected=entries.iter().take(64).map(|(key,e)|(key.clone(),e.token,e.local)).collect();}
            *cursor=selected.last().map(|s|s.0.clone());selected
        };
        let mut removed=0;
        for (key,token,local) in selected {
            let (_,name):(String,String)=serde_json::from_str(&key)?;
            let subscribers=metadata.session_subscribers(&name).await?;
            let primaries=metadata.session_primary_endpoints(&name).await?;
            if subscribers.iter().any(|s|s.endpoint==endpoint) && (primaries.is_empty() || primaries.iter().any(|p|p==endpoint)) {continue;}
            let mut entries=self.entries.lock();
            // Remote primary selection does not retire local request ownership.
            // Active writers still need this confirmed projection for their next
            // incremental publication, even when another host serves the session.
            if entries.get(&key).is_some_and(|e|e.users.active()) {continue;}
            if entries.get(&key).is_some_and(|e|e.token==token && e.local==local && !e.building) {
                let session=self.store.close_retained(token,local)?;
                let retired=entries.remove(&key);removed+=1;
                // Both can own large page/replica projections. The cache lock
                // protects removal, not destruction of the removed resources.
                drop(entries);
                let release=|| {drop(retired);drop(session);};
                if let Some(events)=self.store.replicas.capacity_events() {
                    events.batch_notifications(release);
                } else {release();}
            }
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use crate::{global_param::{local_transport::LocalTransport,replicas::{ReplicaKey,PageIdentity},
        sessions::{StreamUpdate,PageRef},transfers::{PhysicalTransfers,TransferLimits}},memory::{Location,StorageMedium}};

    #[test]
    fn prepared_projection_keeps_version_ownership_charges_and_failure_cleanup() {
        for confirm in [false,true] {
            let replicas=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
            let cache=Arc::new(SessionCache::<usize>::new(1,SessionLimits {max_sessions:2,max_streams:2,max_pages_per_session:8,
                max_retained_pages:16,max_publication_pages:16,max_retained_bytes:128},replicas).unwrap());
            let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
            let prepared=cache.prepare_with("p","s",0,scope.clone(),true,|store,token,local|
                store.commit_versioned_sources(token,crate::global_param::sessions::CommitVersion::Exact(local),vec![],Some(&scope),64,
                    &std::collections::HashMap::new(),|_,_,charge|Ok(Some(crate::global_param::sessions::Attachment::new(7usize,charge))),||Ok(()))).unwrap();
            let original=prepared.resources.clone();prepared.confirm(0);
            let projection=original.with_projected_updates_sources(vec![],64,&std::collections::HashMap::new(),|_,_,charge|
                Ok(crate::global_param::sessions::Attachment::new(9usize,charge))).unwrap();
            assert_eq!(cache.retained_bytes(),128);
            assert!(projection.matches_full_updates(&[]).unwrap());
            assert!(!projection.matches_full_updates(&[StreamUpdate {stream:"unknown".into(),start:0,pages:vec![]}]).unwrap());
            assert!(cache.prepare_initial_projection("p","s",1,scope.clone(),&projection).unwrap().is_none());
            assert!(cache.prepare_initial_projection("p","other",0,scope.clone(),&projection).unwrap().is_none());
            let next=cache.prepare_initial_projection("p","s",0,scope.clone(),&projection).unwrap().unwrap();
            assert!(next.prior.is_none());assert_eq!(cache.retained_bytes(),128);
            assert_eq!(next.resources.replay_identity().version,original.replay_identity().version+1);
            assert!(cache.prepare_initial_projection("p","s",0,scope.clone(),&projection).unwrap().is_none());
            if confirm {
                next.confirm_data(1,Arc::new(9));
                assert_eq!(*cache.confirmed_data("p","s").unwrap(),9);
                assert!(cache.prepare_initial_projection("p","s",1,scope.clone(),&projection).unwrap().is_none(),"old projection cannot replace the new generation");
                cache.forget("p","s").unwrap();
            } else {drop(next);assert!(cache.entries.lock().is_empty());}
            drop(projection);drop(original);assert_eq!(cache.retained_bytes(),0);
        }
    }

    #[test]
    fn idle_cleanup_drops_removed_data_without_holding_cache_registry() {
        use crate::global_param::sessions::SessionMaintenance;
        struct Data {cache:std::sync::Weak<SessionCache<Data>>,released:Arc<std::sync::atomic::AtomicBool>}
        impl Drop for Data {fn drop(&mut self) {
            let cache=self.cache.upgrade().unwrap();
            assert!(cache.entries.try_lock().is_some(),"removed data destructor must not hold registry lock");
            self.released.store(true,std::sync::atomic::Ordering::Release);
        }}
        let store=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let cache=Arc::new(SessionCache::<Data>::new(1,SessionLimits {max_sessions:2,max_streams:2,max_pages_per_session:8,
            max_retained_pages:16,max_publication_pages:16,max_retained_bytes:128},store).unwrap());
        let released=Arc::new(std::sync::atomic::AtomicBool::new(false));
        let token=cache.store.open_named("p","s").unwrap();
        cache.entries.lock().insert(cache_key("p","s"),Entry {users:Default::default(),token,local:0,visible:Some(0),building:false,
            data:Some(Arc::new(Data {cache:Arc::downgrade(&cache),released:released.clone()}))});
        let metadata=crate::global_param::metadata::redis::RedisMetadata::new_local("drop-outside-cache").unwrap();
        assert_eq!(omni_native_runtime::task::block_on(cache.cleanup_idle(&metadata,"local")).unwrap(),1);
        assert!(released.load(std::sync::atomic::Ordering::Acquire));
        assert!(cache.entries.lock().is_empty());assert!(!cache.store.active());
    }

    #[test]
    fn failed_capacity_reservation_preserves_confirmed_predecessor_and_allows_retry() {
        let replicas=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        let cache=Arc::new(SessionCache::<usize>::new(1,SessionLimits {max_sessions:4,max_streams:2,max_pages_per_session:8,
            max_retained_pages:16,max_publication_pages:16,max_retained_bytes:128},replicas).unwrap());
        let scope=Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false))));
        let project=|store:&SessionStore,token:SessionToken,local:u64|
            store.commit_versioned_sources(token,crate::global_param::sessions::CommitVersion::Exact(local),vec![],Some(&scope),64,
                &std::collections::HashMap::new(),|_,_,charge|Ok(Some(crate::global_param::sessions::Attachment::new((),charge))),||Ok(()));
        cache.prepare_with("p","a",7,scope.clone(),true,project).unwrap().confirm_data(7,Arc::new(7));
        cache.prepare_with("p","b",9,scope.clone(),true,project).unwrap().confirm_data(9,Arc::new(9));
        assert_eq!(cache.retained_bytes(),128);
        let ticket=match cache.prepare_with("p","a",7,scope.clone(),false,project) {
            Err(DataFlowError::DeviceCapacity(ticket))=>ticket,_=>panic!("expected native capacity ticket")};
        assert!(ticket.unchanged(),"failed reservation does not wake itself");
        assert_eq!(*cache.confirmed_data("p","a").unwrap(),7);
        assert!(cache.resources("p","a",7,scope.clone()).is_ok());
        assert_eq!(cache.retained_bytes(),128);
        assert!(matches!(cache.prepare_with("p","new",0,scope.clone(),true,project),Err(DataFlowError::DeviceCapacity(_))));
        assert!(!cache.entries.lock().contains_key(&cache_key("p","new")));
        cache.forget("p","b").unwrap();assert!(!ticket.unchanged(),"physical charge release wakes the original ticket");
        cache.prepare_with("p","a",7,scope.clone(),false,project).unwrap().confirm_data(8,Arc::new(8));
        assert_eq!(*cache.confirmed_data("p","a").unwrap(),8);
        assert_eq!(cache.retained_bytes(),64);
        cache.forget("p","a").unwrap();assert_eq!(cache.retained_bytes(),0);
    }

    #[test]
    fn confirmed_projection_preserves_old_readers_and_rejects_stale_or_cancelled_install() {
        omni_native_runtime::task::block_on(async {
            let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            let page=|id|PageIdentity {parameter:"joint".into(),revision:"r".into(),schema:"s".into(),component:"data".into(),page_id:id};
            let transport=Arc::new(LocalTransport::default());transport.register_location(key.location.clone(),8,8).unwrap();
            let replicas=Arc::new(ReplicaStore::new(transport));for id in 1..=3 {drop(replicas.initialize(&page(id),&key,&[id as u8;8]).await.unwrap());}
            let cache=Arc::new(SessionCache::<usize>::new(1,SessionLimits {max_sessions:4,max_streams:2,max_pages_per_session:8,
                max_retained_pages:16,max_publication_pages:16,max_retained_bytes:1024},replicas.clone()).unwrap());
            let transfers=PhysicalTransfers::new(1,replicas,TransferLimits {workers:1,capacity:8,reserved_demand:1,
                max_records:16,max_active_bytes:128,aging_ms:100}).unwrap();
            let owner=transfers.open_owner().unwrap();
            let scopes=transfers.request_scopes(&[(owner,1),(owner,2)]).unwrap();
            let reference=|id|PageRef {page:page(id),replica:key.clone()};
            let prepared=cache.prepare_with("joint","s",7,scopes[0].clone(),true,|store,token,local|
                store.commit(token,local,vec![StreamUpdate {stream:"rows".into(),start:0,pages:vec![reference(1)]}])).unwrap();
            prepared.confirm_data(7,Arc::new(7));
            let old=cache.resources("joint","s",7,scopes[0].clone()).unwrap();
            let projected=old.with_ready_streams(vec![("rows".into(),vec![reference(2)])]).unwrap();
            let held=cache.retained_pages();
            let installed=cache.install_confirmed_projection("joint","s",7,8,&projected,Arc::new(8)).unwrap().unwrap();
            assert_eq!(cache.retained_pages(),held,"install shares existing charges");
            assert!(std::ptr::eq(installed.sources(),projected.sources()));
            assert_eq!(old.read("rows",0).unwrap(),vec![1;8]);
            assert_eq!(installed.read("rows",0).unwrap(),vec![2;8]);
            assert_eq!(*cache.confirmed_data("joint","s").unwrap(),8);
            let current=cache.resources("joint","s",8,scopes[0].clone()).unwrap();
            assert_eq!(current.identity().unwrap().session,old.identity().unwrap().session);
            assert_eq!(current.identity().unwrap().version,old.identity().unwrap().version+1);
            assert!(cache.install_confirmed_projection("joint","s",7,9,&projected,Arc::new(9)).unwrap().is_none());
            assert!(cache.install_confirmed_projection("joint","missing",8,9,&current,Arc::new(9)).unwrap().is_none());
            assert!(cache.install_confirmed_projection("joint","s",8,8,&current,Arc::new(8)).is_err());
            let cancelled=current.with_ready_streams(vec![("rows".into(),vec![reference(3)])]).unwrap();
            scopes[0].cancel();
            assert!(matches!(cache.install_confirmed_projection("joint","s",8,9,&cancelled,Arc::new(9)),Err(DataFlowError::Cancelled)));
            assert_eq!(cache.resources("joint","s",8,scopes[1].clone()).unwrap().read("rows",0).unwrap(),vec![2;8]);
            assert_eq!(*cache.confirmed_data("joint","s").unwrap(),8);
        });
    }
}
