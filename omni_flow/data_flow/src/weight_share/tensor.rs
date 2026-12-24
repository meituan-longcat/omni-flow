//! Per-location loading authority for real shared-pool tensors. Ready entries
//! remain resident until WeightShare/MM exits, independent of loader owners.
use super::*;
use crate::{memory::Location,tmp_param::{TensorArena,TensorLease,TensorSpec}};
use serde::{Deserialize,Serialize};
#[derive(Clone,PartialEq,Eq,Hash)]
pub(super) enum LoaderDomain {Host,Device(u32),File(String)}
fn domain(location:&Location)->LoaderDomain {match &location.storage {
    crate::memory::StorageMedium::Host {..}=>LoaderDomain::Host,
    crate::memory::StorageMedium::Device {device}=>LoaderDomain::Device(*device),
    crate::memory::StorageMedium::File {volume}=>LoaderDomain::File(volume.clone()),
}}
pub(super) struct TensorLoader {pub token:LoadToken,pub owner:OwnerToken,pub loading:HashSet<TensorWeightKey>}
#[derive(Clone,Debug,PartialEq,Eq,Hash,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorWeightKey {pub key:WeightKey,pub location:Location}
pub struct TensorWeightLease {tensor:Arc<TensorLease>,_charge:Arc<Charge>}
impl TensorWeightLease {pub fn tensor(&self)->&Arc<TensorLease> {&self.tensor}}
pub struct TensorWeightWriter {
    pub batch:crate::tmp_param::TensorWriteBatch,
    key:TensorWeightKey,ticket:LoadTicket,_attempt:Attempt,quarantine:Arc<Mutex<Vec<Arc<Charge>>>>,
}
impl Drop for TensorWeightWriter {
    fn drop(&mut self) {
        if self.batch.requires_quarantine() {self.quarantine.lock().push(self._attempt._charge.clone());}
    }
}
struct Attempt {_charge:Arc<Charge>,writing:Arc<AtomicBool>}
impl Drop for Attempt {fn drop(&mut self) {self.writing.store(false,Ordering::Release);}}
#[derive(Clone,Debug,Serialize)]
#[serde(tag="state",rename_all="snake_case")]
pub enum TensorWeightStatus {Loading {spec:TensorSpec,ticket:LoadTicket},Ready {spec:TensorSpec}}
pub(super) enum Entry {
    Loading {spec:TensorSpec,ticket:LoadTicket,charge:Arc<Charge>,writing:Arc<AtomicBool>},
    Ready {lease:Arc<TensorWeightLease>,ticket:LoadTicket},
}
impl WeightShare {
    pub(crate) fn validate_tensor_producer(&self,owner:OwnerToken,key:&TensorWeightKey,ticket:LoadTicket,spec:&TensorSpec)->Result<()> {
        let state=self.state.lock();Self::tensor_authorize(&state,&key.location,ticket.loader)?;
        if state.tensor_loaders[&domain(&key.location)].owner!=owner {
            return Err(DataFlowError::Stale("weight tensor producer owner".into()));
        }
        match state.tensors.get(key) {
            Some(Entry::Loading {spec:actual,ticket:actual_ticket,..}) if actual==spec && *actual_ticket==ticket=>Ok(()),
            _=>Err(DataFlowError::Stale("weight tensor producer ticket/spec".into())),
        }
    }
    fn tensor_charge(&self,key:&TensorWeightKey,ticket:LoadTicket)->Result<(Attempt,TensorSpec)> {
        let state=self.state.lock();Self::tensor_authorize(&state,&key.location,ticket.loader)?;
        match state.tensors.get(key) {
            Some(Entry::Loading {spec,ticket:actual,charge,writing}) if *actual==ticket=> {
                writing.compare_exchange(false,true,Ordering::AcqRel,Ordering::Acquire)
                    .map_err(|_|DataFlowError::Busy("weight tensor writer already active".into()))?;
                Ok((Attempt {_charge:charge.clone(),writing:writing.clone()},spec.clone()))
            },
            _=>Err(DataFlowError::Stale("weight tensor loading ticket".into())),
        }
    }
    /// Binds the existing reservation charge to every in-flight producer, so
    /// owner death cannot permit concurrent loaders to reuse its byte budget.
    pub fn prepare_tensor_device(&self,key:&TensorWeightKey,ticket:LoadTicket,arena:&TensorArena)->Result<TensorWeightWriter> {
        let (attempt,spec)=self.tensor_charge(key,ticket)?;
        if &key.location!=arena.location() {return Err(DataFlowError::Invalid("weight producer pool mismatch".into()));}
        let batch=arena.prepare_native_batch(&[spec])?;
        Ok(TensorWeightWriter {batch,key:key.clone(),ticket,_attempt:attempt,quarantine:self.tensor_quarantine.clone()})
    }
    pub fn finish_tensor_device(&self,writer:&mut TensorWeightWriter)->Result<Arc<TensorWeightLease>> {
        let tensor=writer.batch.take_ready()?.remove(0);
        self.commit_tensor(&writer.key,writer.ticket,tensor)
    }
    pub async fn write_tensor(&self,key:&TensorWeightKey,ticket:LoadTicket,arena:&TensorArena,bytes:Vec<u8>)->Result<Arc<TensorWeightLease>> {
        self.write_tensor_with_gate(key,ticket,arena,bytes,||Ok(())).await
    }
    pub async fn write_tensor_with_gate(&self,key:&TensorWeightKey,ticket:LoadTicket,arena:&TensorArena,bytes:Vec<u8>,gate:impl FnOnce()->Result<()>)->Result<Arc<TensorWeightLease>> {
        let (_attempt,spec)=self.tensor_charge(key,ticket)?;
        if &key.location!=arena.location() {return Err(DataFlowError::Invalid("weight writer pool mismatch".into()));}
        let tensor=match arena.write_batch(&[spec],&[bytes]).await {
            Ok(mut tensors)=>tensors.remove(0),
            Err(error)=> {
                if matches!(error,DataFlowError::Quarantined(_)) {self.tensor_quarantine.lock().push(_attempt._charge.clone());}
                return Err(error);
            }
        };
        gate()?;self.commit_tensor(key,ticket,tensor)
    }
    fn tensor_authorize(state:&State,location:&Location,token:LoadToken)->Result<()> {
        let loader=state.tensor_loaders.get(&domain(location)).filter(|l|l.token==token)
            .ok_or_else(||DataFlowError::Stale("tensor weight loader authority".into()))?;
        Self::active_owner(state,loader.owner)?;Ok(())
    }
    pub fn try_tensor_load_lock(&self,owner:OwnerToken,location:&Location)->Result<LoadToken> {
        let mut state=self.state.lock();Self::active_owner(&state,owner)?;
        if location.epoch!=self.epoch || location.pool.is_empty() {return Err(DataFlowError::Invalid("weight pool epoch/identity".into()));}
        if let Some(loader)=state.tensor_loaders.get(&domain(location)) {
            if loader.owner==owner {return Ok(loader.token);}
            return Err(DataFlowError::Busy("tensor device loader held".into()));
        }
        let token=LoadToken {epoch:self.epoch,sequence:Self::sequence(&mut state)?};
        state.tensor_loaders.insert(domain(location),TensorLoader {token,owner,loading:HashSet::new()});Ok(token)
    }
    pub fn release_tensor_load_lock(&self,location:&Location,token:LoadToken)->Result<()> {
        let mut state=self.state.lock();Self::tensor_authorize(&state,location,token)?;
        if !state.tensor_loaders[&domain(location)].loading.is_empty() {return Err(DataFlowError::Busy("unfinished tensor weights".into()));}
        state.tensor_loaders.remove(&domain(location));Ok(())
    }
    /// Same owner/ticket/spec replay reserves no additional capacity. A Ready
    /// entry is observed through status/acquire and never reset to Loading.
    pub fn begin_tensor(&self,token:LoadToken,key:TensorWeightKey,spec:TensorSpec,arena:&TensorArena)->Result<LoadTicket> {
        key.key.validate()?;spec.validate(arena.capacity_bytes()?)?;
        if &key.location!=arena.location() || spec.byte_len()?>self.limits.max_weight_bytes {
            return Err(DataFlowError::Invalid("weight tensor pool or size".into()));
        }
        let mut state=self.state.lock();Self::tensor_authorize(&state,&key.location,token)?;
        if state.retired.contains(&(key.key.model.clone(),key.key.revision.clone())) {
            return Err(DataFlowError::Stale("weight revision already retired".into()));
        }
        if let Some(entry)=state.tensors.get(&key) {
            return match entry {
                Entry::Loading {spec:existing,ticket,..} if existing==&spec && ticket.loader==token=>Ok(*ticket),
                Entry::Ready {..}=>Err(DataFlowError::Busy("weight is already ready".into())),
                _=>Err(DataFlowError::Stale("weight load identity/spec mismatch".into())),
            };
        }
        if state.entries.len()+state.tensors.len()>=self.limits.max_weights {return Err(DataFlowError::Exhausted("weight count limit".into()));}
        let ticket=LoadTicket {loader:token,generation:Self::sequence(&mut state)?};
        let bytes=arena.reservation_bytes(&spec)?;
        self.used.try_update(Ordering::AcqRel,Ordering::Acquire,|n|n.checked_add(bytes).filter(|n|*n<=self.limits.capacity_bytes))
            .map_err(|_|DataFlowError::Exhausted("weight tensor capacity".into()))?;
        let charge=Arc::new(Charge {bytes,used:self.used.clone()});
        state.tensor_loaders.get_mut(&domain(&key.location)).unwrap().loading.insert(key.clone());
        state.tensors.insert(key,Entry::Loading {spec,ticket,charge,writing:Arc::new(AtomicBool::new(false))});Ok(ticket)
    }
    /// TensorLease can only be created by completed physical writes/copies or
    /// a verified producer event, never by a caller's boolean Ready assertion.
    pub fn commit_tensor(&self,key:&TensorWeightKey,ticket:LoadTicket,tensor:Arc<TensorLease>)->Result<Arc<TensorWeightLease>> {
        let mut state=self.state.lock();Self::tensor_authorize(&state,&key.location,ticket.loader)?;
        if let Some(Entry::Ready {lease,ticket:actual})=state.tensors.get(key) {
            if *actual==ticket && lease.tensor.allocation()==tensor.allocation() && lease.tensor.spec()==tensor.spec() {return Ok(lease.clone());}
            return Err(DataFlowError::Stale("weight tensor commit replay changed".into()));
        }
        let charge=match state.tensors.get(key) {
            Some(Entry::Loading {spec,ticket:actual,charge,..}) if *actual==ticket && spec==tensor.spec()
                && key.location==tensor.allocation().location && charge.bytes==tensor.reserved_bytes()=>charge.clone(),
            _=>return Err(DataFlowError::Stale("weight tensor ticket/layout/allocation mismatch".into())),
        };
        tensor.retain_capacity_charge(charge.clone());
        let lease=Arc::new(TensorWeightLease {tensor,_charge:charge});
        state.tensor_loaders.get_mut(&domain(&key.location)).unwrap().loading.remove(key);
        state.tensors.insert(key.clone(),Entry::Ready {lease:lease.clone(),ticket});Ok(lease)
    }
    pub fn tensor_status(&self,key:&TensorWeightKey,expected:&TensorSpec)->Result<TensorWeightStatus> {
        let state=self.state.lock();
        match state.tensors.get(key) {
            Some(Entry::Loading {spec,ticket,..}) if spec==expected=>Ok(TensorWeightStatus::Loading {spec:spec.clone(),ticket:*ticket}),
            Some(Entry::Ready {lease,..}) if lease.tensor.spec()==expected=>Ok(TensorWeightStatus::Ready {spec:expected.clone()}),
            Some(_)=>Err(DataFlowError::Stale("weight tensor layout mismatch".into())),
            None=>Err(DataFlowError::NotFound("weight tensor".into())),
        }
    }
    pub fn lookup_tensor(&self,key:&TensorWeightKey)->Option<Arc<TensorWeightLease>> {
        match self.state.lock().tensors.get(key) {Some(Entry::Ready {lease,..})=>Some(lease.clone()),_=>None}
    }
    pub fn acquire_tensor(&self,key:&TensorWeightKey,expected:&TensorSpec)->Result<Arc<TensorWeightLease>> {
        let state=self.state.lock();
        match state.tensors.get(key) {
            Some(Entry::Ready {lease,..}) if lease.tensor.spec()==expected=>Ok(lease.clone()),
            Some(Entry::Ready {..})=>Err(DataFlowError::Stale("weight tensor layout mismatch".into())),
            Some(_)=>Err(DataFlowError::Busy("weight tensor loading".into())),
            None=>Err(DataFlowError::NotFound("weight tensor".into())),
        }
    }
    /// Acquire a ready tensor and record `owner` as an active reader.
    /// Reader membership is automatically cleared when `owner` disconnects or closes.
    pub fn acquire_tensor_for_owner(&self,owner:OwnerToken,key:&TensorWeightKey,expected:&TensorSpec)->Result<Arc<TensorWeightLease>> {
        let mut state=self.state.lock();
        Self::active_owner(&state,owner)?;
        let lease=match state.tensors.get(key) {
            Some(Entry::Ready {lease,..}) if lease.tensor.spec()==expected=>lease.clone(),
            Some(Entry::Ready {..})=>return Err(DataFlowError::Stale("weight tensor layout mismatch".into())),
            Some(_)=>return Err(DataFlowError::Busy("weight tensor loading".into())),
            None=>return Err(DataFlowError::NotFound("weight tensor".into())),
        };
        state.tensor_readers.entry(key.clone()).or_default().insert(owner);
        state.owner_tensors.entry(owner).or_default().insert(key.clone());
        Ok(lease)
    }
    /// Evict ready tensors on `location` whose `tensor` name starts with
    /// `scope_prefix` and does NOT start with `keep_prefix`, provided no active
    /// reader owner still references them. Unlike `retire_revision`, evicted
    /// prefixes remain reloadable in the same MM epoch.
    pub fn reconcile_tensor_prefix(
        &self,
        token: LoadToken,
        location: &Location,
        scope_prefix: &str,
        keep_prefix: Option<&str>,
    ) -> Result<(usize, usize)> {
        self.reconcile_tensor_prefix_with_names(token, location, scope_prefix, keep_prefix, None)
    }
    pub fn reconcile_tensor_prefix_with_names(
        &self,
        token: LoadToken,
        location: &Location,
        scope_prefix: &str,
        keep_prefix: Option<&str>,
        keep_names: Option<&HashSet<String>>,
    ) -> Result<(usize, usize)> {
        if scope_prefix.len() > 512 {
            return Err(DataFlowError::Invalid("weight scope prefix".into()));
        }
        if let Some(keep) = keep_prefix {
            if keep.is_empty() || keep.len() > 512 || (!scope_prefix.is_empty() && !keep.starts_with(scope_prefix)) {
                return Err(DataFlowError::Invalid("weight keep prefix must reside inside scope prefix".into()));
            }
        }
        let mut state = self.state.lock();
        Self::tensor_authorize(&state, location, token)?;
        let mut evict_keys = Vec::new();
        let mut kept = 0usize;
        for (key, entry) in &state.tensors {
            if &key.location != location || (!scope_prefix.is_empty() && !key.key.tensor.starts_with(scope_prefix)) {
                continue;
            }
            if keep_prefix.is_some_and(|keep| key.key.tensor.starts_with(keep))
                || keep_names.is_some_and(|names| names.contains(&key.key.tensor))
            {
                kept += 1;
                continue;
            }
            if matches!(entry, Entry::Loading {..}) {
                return Err(DataFlowError::Busy("weight scope contains loading tensor".into()));
            }
            if state.tensor_readers.get(key).is_some_and(|readers| !readers.is_empty()) {
                // Preserve any tensor still actively borrowed by a live co-located
                // role (for example, single-node PD where Prefill and Decode share
                // a GPU with different distributed strategies), while still
                // evicting all zero-reader incompatible/orphaned weights.
                kept += 1;
                continue;
            }
            evict_keys.push(key.clone());
        }
        let mut retired = Vec::with_capacity(evict_keys.len());
        for key in &evict_keys {
            if let Some(entry) = state.tensors.remove(key) {
                retired.push(entry);
            }
            state.tensor_readers.remove(key);
        }
        let evicted = retired.len();
        drop(state);
        drop(retired);
        Ok((evicted, kept))
    }
    pub fn tensor_reader_count(&self, key: &TensorWeightKey) -> usize {
        self.state.lock().tensor_readers.get(key).map_or(0, HashSet::len)
    }
    pub fn abort_tensor(&self,key:&TensorWeightKey,ticket:LoadTicket)->Result<()> {
        let mut state=self.state.lock();Self::tensor_authorize(&state,&key.location,ticket.loader)?;
        if matches!(state.tensors.get(key),Some(Entry::Loading {ticket:actual,writing,..}) if *actual==ticket && writing.load(Ordering::Acquire)) {
            return Err(DataFlowError::Busy("weight tensor writer active".into()));
        }
        if !matches!(state.tensors.get(key),Some(Entry::Loading {ticket:actual,..}) if *actual==ticket) {
            return Err(DataFlowError::Stale("weight tensor abort ticket".into()));
        }
        state.tensor_loaders.get_mut(&domain(&key.location)).unwrap().loading.remove(key);
        let retired=state.tensors.remove(key);drop(state);drop(retired);Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,memory::StorageMedium,weight_share::Dtype};
    fn setup()->(WeightShare,TensorArena,TensorArena) {
        let transport=Arc::new(LocalTransport::for_endpoint("weight-test",1).unwrap());
        let a=Location {endpoint:"weight-test".into(),epoch:1,pool:"weights-a".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let mut b=a.clone();b.pool="weights-b".into();
        transport.register_location(a.clone(),4,4096).unwrap();transport.register_location(b.clone(),4,4096).unwrap();
        let store=WeightShare::new(1,WeightLimits {capacity_bytes:16384,max_weights:8,max_weight_bytes:4096}).unwrap();
        (store,TensorArena::new(transport.clone(),a,4096).unwrap(),TensorArena::new(transport,b,4096).unwrap())
    }
    fn owner(store:&WeightShare,id:u64)->OwnerToken {
        let owner=OwnerToken {epoch:1,id};store.bind_owner(owner,Arc::new(AtomicBool::new(false))).unwrap();owner
    }
    fn key(arena:&TensorArena,name:&str)->TensorWeightKey {TensorWeightKey {key:WeightKey {model:"checkpoint".into(),revision:"1".into(),tensor:name.into()},location:arena.location().clone()}}
    fn spec()->TensorSpec {TensorSpec::contiguous(Dtype::F32,vec![2])}
    #[test]
    fn tensor_weights_per_location_loader_replay_ready_residency_and_reader() {
        let (store,a,b)=setup();let first=owner(&store,1);let other=owner(&store,2);
        let token=store.try_tensor_load_lock(first,a.location()).unwrap();
        assert_eq!(token,store.try_tensor_load_lock(first,a.location()).unwrap());
        assert!(store.try_tensor_load_lock(other,a.location()).is_err());
        assert!(store.try_tensor_load_lock(other,b.location()).is_err());
        assert_eq!(token,store.try_tensor_load_lock(first,b.location()).unwrap());
        let key=key(&a,"shared-y");let ticket=store.begin_tensor(token,key.clone(),spec(),&a).unwrap();
        assert_eq!(ticket,store.begin_tensor(token,key.clone(),spec(),&a).unwrap());assert_eq!(store.used_bytes(),4096);
        assert!(store.acquire_tensor(&key,&spec()).is_err());
        let lease=omni_native_runtime::task::block_on(store.write_tensor(&key,ticket,&a,vec![1;8])).unwrap();
        assert_eq!(lease.tensor().read().unwrap(),vec![1;8]);
        assert!(Arc::ptr_eq(&lease,&store.commit_tensor(&key,ticket,lease.tensor().clone()).unwrap()));
        store.release_tensor_load_lock(a.location(),token).unwrap();store.close_owner(first);
        assert!(Arc::ptr_eq(&lease,&store.acquire_tensor(&key,&spec()).unwrap()));
        let replacement=store.try_tensor_load_lock(other,a.location()).unwrap();
        assert!(store.begin_tensor(replacement,key.clone(),spec(),&a).is_err());
        assert_eq!(store.used_bytes(),4096);store.release_tensor_load_lock(b.location(),replacement).unwrap();
        drop(store);assert_eq!(lease.tensor().read().unwrap(),vec![1;8]);
    }
    #[test]
    fn tensor_loader_death_retries_unfinished_but_keeps_inflight_charge_and_ready() {
        let (store,a,_)=setup();let first=owner(&store,1);let other=owner(&store,2);
        let token=store.try_tensor_load_lock(first,a.location()).unwrap();let key=key(&a,"unfinished");
        let ticket=store.begin_tensor(token,key.clone(),spec(),&a).unwrap();
        let (attempt,_)=store.tensor_charge(&key,ticket).unwrap();
        assert!(store.tensor_charge(&key,ticket).is_err());assert!(store.abort_tensor(&key,ticket).is_err());
        store.close_owner(first);assert_eq!(store.used_bytes(),4096);
        let next=store.try_tensor_load_lock(other,a.location()).unwrap();let retry=store.begin_tensor(next,key.clone(),spec(),&a).unwrap();
        assert_ne!(ticket,retry);assert_eq!(store.used_bytes(),8192);
        let late=omni_native_runtime::task::block_on(a.write_batch(&[spec()],&[vec![9;8]])).unwrap().remove(0);
        assert!(store.commit_tensor(&key,ticket,late).is_err());drop(attempt);assert_eq!(store.used_bytes(),4096);
        let reader=omni_native_runtime::task::block_on(store.write_tensor(&key,retry,&a,vec![3;8])).unwrap();store.close_owner(other);
        assert_eq!(store.acquire_tensor(&key,&spec()).unwrap().tensor().read().unwrap(),vec![3;8]);
        assert_eq!(reader.tensor().read().unwrap(),vec![3;8]);assert_eq!(store.used_bytes(),4096);
    }
    #[test]
    fn retire_revision_removes_ready_tensors_and_blocks_tensor_reload() {
        let (store,a,_)=setup();let first=owner(&store,1);
        let cpu_token=store.try_load_lock_for(first).unwrap();
        let tensor_token=store.try_tensor_load_lock(first,a.location()).unwrap();
        let key=key(&a,"retired-w");
        let ticket=store.begin_tensor(tensor_token,key.clone(),spec(),&a).unwrap();
        assert!(matches!(store.retire_revision(cpu_token,"checkpoint","1"),Err(DataFlowError::Busy(_))));
        let reader=omni_native_runtime::task::block_on(store.write_tensor(&key,ticket,&a,vec![5;8])).unwrap();
        assert_eq!(store.retire_revision(cpu_token,"checkpoint","1").unwrap(),1);
        assert!(matches!(store.acquire_tensor(&key,&spec()),Err(DataFlowError::NotFound(_))));
        assert!(matches!(store.begin_tensor(tensor_token,key.clone(),spec(),&a),Err(DataFlowError::Stale(_))));
        assert_eq!(reader.tensor().read().unwrap(),vec![5;8]);
        drop(reader);
        assert_eq!(store.used_bytes(),0);
    }
    #[test]
    fn reconcile_tensor_prefix_tracks_owner_readers_and_allows_reload_after_owner_death() {
        let (store,a,_)=setup();
        let old_owner=owner(&store,1);
        let new_owner=owner(&store,2);
        let old_token=store.try_tensor_load_lock(old_owner,a.location()).unwrap();
        let k_old=key(&a,"ckpt.tp2_r0.w");
        let t_old=store.begin_tensor(old_token,k_old.clone(),spec(),&a).unwrap();
        let _w=omni_native_runtime::task::block_on(store.write_tensor(&k_old,t_old,&a,vec![7;8])).unwrap();
        drop(_w);
        let reader_lease=store.acquire_tensor_for_owner(old_owner,&k_old,&spec()).unwrap();
        assert_eq!(store.tensor_reader_count(&k_old),1);
        store.release_tensor_load_lock(a.location(),old_token).unwrap();

        // While old_owner holds an active reader reference (e.g. co-located PD
        // with another strategy on the same GPU), k_old is safely retained.
        let new_token=store.try_tensor_load_lock(new_owner,a.location()).unwrap();
        assert_eq!(
            store.reconcile_tensor_prefix(new_token,a.location(),"ckpt.",Some("ckpt.tp4_r0.")).unwrap(),
            (0,1)
        );
        assert_eq!(store.used_bytes(),4096);

        // Simulate old_owner crash/EOF and reader lease release -> reader tracking clears automatically.
        drop(reader_lease);
        store.close_owner(old_owner);
        assert_eq!(store.tensor_reader_count(&k_old),0);

        // Same strategy keeps k_old; different strategy evicts k_old and frees capacity.
        assert_eq!(store.reconcile_tensor_prefix(new_token,a.location(),"ckpt.",Some("ckpt.tp2_r0.")).unwrap(),(0,1));
        assert_eq!(store.used_bytes(),4096);
        assert_eq!(store.reconcile_tensor_prefix(new_token,a.location(),"ckpt.",Some("ckpt.tp4_r0.")).unwrap(),(1,0));
        assert_eq!(store.used_bytes(),0);

        // Reloading the evicted key in the same MM epoch succeeds (no permanent tombstone).
        let t_reload=store.begin_tensor(new_token,k_old.clone(),spec(),&a).unwrap();
        let reloaded=omni_native_runtime::task::block_on(store.write_tensor(&k_old,t_reload,&a,vec![9;8])).unwrap();
        assert_eq!(reloaded.tensor().read().unwrap(),vec![9;8]);
        store.release_tensor_load_lock(a.location(),new_token).unwrap();
    }
    #[test]
    fn reconcile_tensor_prefix_with_names_keeps_partial_distributed_weights_and_evicts_incompatible() {
        let (store,a,_)=setup();
        let o1=owner(&store,1);
        let o2=owner(&store,2);
        let t1=store.try_tensor_load_lock(o1,a.location()).unwrap();
        let k_attn_tp2=key(&a,"ckpt.eng_sglang.attn.tp2_r0");
        let k_expert_ep2=key(&a,"ckpt.eng_sglang.experts.ep2_r0");
        let k_norm_rep=key(&a,"ckpt.eng_sglang.norm.rep");
        for k in [&k_attn_tp2,&k_expert_ep2,&k_norm_rep] {
            let ticket=store.begin_tensor(t1,k.clone(),spec(),&a).unwrap();
            let _w=omni_native_runtime::task::block_on(store.write_tensor(k,ticket,&a,vec![4;8])).unwrap();
        }
        store.release_tensor_load_lock(a.location(),t1).unwrap();
        store.close_owner(o1);
        assert_eq!(store.used_bytes(),4096*3);

        let t2=store.try_tensor_load_lock(o2,a.location()).unwrap();
        let keep:HashSet<String>=["ckpt.eng_sglang.experts.ep2_r0".into(),"ckpt.eng_sglang.norm.rep".into()].into();
        assert_eq!(
            store.reconcile_tensor_prefix_with_names(t2,a.location(),"ckpt.",None,Some(&keep)).unwrap(),
            (1,2)
        );
        assert_eq!(store.used_bytes(),4096*2);
        assert!(matches!(store.acquire_tensor(&k_attn_tp2,&spec()),Err(DataFlowError::NotFound(_))));
        assert_eq!(store.acquire_tensor(&k_expert_ep2,&spec()).unwrap().tensor().read().unwrap(),vec![4;8]);
        assert_eq!(store.acquire_tensor(&k_norm_rep,&spec()).unwrap().tensor().read().unwrap(),vec![4;8]);
        store.release_tensor_load_lock(a.location(),t2).unwrap();
    }
    #[test]
    fn reconcile_keeps_colocated_active_strategy_while_evicting_zero_reader_stale_shards() {
        let (store,a,_)=setup();
        let live_pd=owner(&store,1);
        let dead_prev=owner(&store,2);
        let incoming=owner(&store,3);

        let t_live=store.try_tensor_load_lock(live_pd,a.location()).unwrap();
        let k_live_tp1=key(&a,"ckpt.eng_sglang.attn.tp1");
        let ticket=store.begin_tensor(t_live,k_live_tp1.clone(),spec(),&a).unwrap();
        let _w=omni_native_runtime::task::block_on(store.write_tensor(&k_live_tp1,ticket,&a,vec![1;8])).unwrap();
        let live_lease=store.acquire_tensor_for_owner(live_pd,&k_live_tp1,&spec()).unwrap();
        store.release_tensor_load_lock(a.location(),t_live).unwrap();

        let t_dead=store.try_tensor_load_lock(dead_prev,a.location()).unwrap();
        let k_dead_tp4=key(&a,"ckpt.eng_sglang.attn.tp4_r0");
        let ticket2=store.begin_tensor(t_dead,k_dead_tp4.clone(),spec(),&a).unwrap();
        let _w2=omni_native_runtime::task::block_on(store.write_tensor(&k_dead_tp4,ticket2,&a,vec![2;8])).unwrap();
        drop(_w2);
        store.release_tensor_load_lock(a.location(),t_dead).unwrap();
        store.close_owner(dead_prev);

        // Incoming TP=2 role keeps live_pd's active TP=1 tensor and evicts dead_prev's 0-reader TP=4 tensor.
        let t_in=store.try_tensor_load_lock(incoming,a.location()).unwrap();
        let keep:HashSet<String>=["ckpt.eng_sglang.attn.tp2_r0".into()].into();
        assert_eq!(
            store.reconcile_tensor_prefix_with_names(t_in,a.location(),"ckpt.",None,Some(&keep)).unwrap(),
            (1,1)
        );
        assert_eq!(store.used_bytes(),4096);
        assert!(matches!(store.acquire_tensor(&k_dead_tp4,&spec()),Err(DataFlowError::NotFound(_))));
        assert_eq!(store.acquire_tensor(&k_live_tp1,&spec()).unwrap().tensor().read().unwrap(),vec![1;8]);
        drop(live_lease);
        store.release_tensor_load_lock(a.location(),t_in).unwrap();
    }
}
