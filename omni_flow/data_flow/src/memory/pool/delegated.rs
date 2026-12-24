//! Member-side physical ranges. The original master task owns every slot;
//! this projection retains backing only and never manufactures a SlotKey.
use super::*;
use crate::memory::CopyBackingBinding;

/// Geometry from a verified task grant, never an independently usable authority.
/// Each tier/rank keeps its own startup layout binding.
#[derive(Clone)]
pub(crate) struct CopyBackingRange {
    pub binding:CopyBackingBinding,pub location:Location,pub slot:u32,pub bytes:usize,pub access:Access,
}
/// One target machine's projection of the original master's pinned ranges.
/// Source ranges may belong to other machines; dispatch must preserve their
/// original authorization and physical completion, not fabricate local slots.
pub(crate) struct CopyMemberBatch {
    pub endpoint:String,pub epoch:u64,
    pub ranges:Vec<CopyBackingRange>,pub routes:Vec<(usize,usize)>,
    local:Option<BackingCopy>,
}

/// Original master pins for a complete submitted range set. No slot number
/// received from a member can construct this value. Geometry-only projection
/// is not authorization without this owner's lifetime and authenticated task.
pub struct RemoteCopyLease {
    pins:Vec<StoragePin>,ranges:Vec<CopyBackingRange>,exposed:bool,local_endpoint:String,
}
impl RemoteCopyLease {
    pub(crate) fn ranges(&self)->&[CopyBackingRange] {&self.ranges}
    /// Call before any member can accept IO. All pins were acquired atomically
    /// with respect to failure: a later invalid range returns no usable prefix.
    pub(crate) fn expose(&mut self)->Result<()> {
        if self.exposed {return Err(DataFlowError::Stale("remote copy already exposed".into()));}
        self.exposed=true;Ok(())
    }
    /// Partition by destination MM, then join every physical outcome before
    /// releasing any original pin. No per-member slot or completion registry.
    ///
    /// # Safety
    /// Dispatch must authenticate this original master task and return Complete
    /// or FailedSafe only after that member's actual physical IO has drained.
    /// Transport errors, lost replies and deadlines must return Unknown. The
    /// returned future belongs to the original scheduler job, not its observer.
    pub(crate) async unsafe fn dispatch<F,Fut>(mut self,routes:&[(usize,usize)],dispatch:F)->Completion
    where F:Fn(CopyMemberBatch)->Fut,Fut:std::future::Future<Output=Completion> {
        if self.exposed {return Completion::Unknown("master copy already exposed".into());}
        let batches=match self.member_batches(routes) {
            Ok(batches)=>batches,
            Err(error)=>return Completion::FailedSafe(error.to_string()),
        };
        if let Err(error)=self.expose() {return Completion::Unknown(error.to_string());}
        let mut pending=batches.into_iter().map(|mut batch| {
            let dispatch=&dispatch;
            Some(Box::pin(omni_native_runtime::task::catch_unwind(async move {
                match batch.local.take() {Some(copy)=>copy.execute().await,None=>dispatch(batch).await}
            })))
        }).collect::<Vec<_>>();
        let mut outcome=Completion::Complete;
        std::future::poll_fn(|cx| {
            let mut waiting=false;
            for member in &mut pending {
                let Some(future)=member else {continue};
                let result=match std::future::Future::poll(future.as_mut(),cx) {
                    std::task::Poll::Pending=>{waiting=true;continue;},
                    std::task::Poll::Ready(result)=>result.unwrap_or_else(|_|Completion::Unknown("member dispatch unwound".into())),
                };
                *member=None;
                match result {
                    Completion::Unknown(error)=>if !matches!(outcome,Completion::Unknown(_)) {outcome=Completion::Unknown(error);},
                    Completion::FailedSafe(error)=>if matches!(outcome,Completion::Complete) {outcome=Completion::FailedSafe(error);},
                    // One member may have written successfully already; the
                    // whole group must abort its dirty output, not retry a
                    // partial group as an untouched capacity wait.
                    Completion::Unavailable(_)=>if matches!(outcome,Completion::Complete) {
                        outcome=Completion::FailedSafe("member capacity unavailable before IO".into());
                    },
                    Completion::Complete=>{},
                }
            }
            if waiting {std::task::Poll::Pending} else {std::task::Poll::Ready(())}
        }).await;
        unsafe {self.finish(outcome)}
    }
    fn member_batches(&self,routes:&[(usize,usize)])->Result<Vec<CopyMemberBatch>> {
        if routes.is_empty() || routes.len()>MAX_SLOTS {
            return Err(DataFlowError::Invalid("master copy route bound".into()));
        }
        let mut used=BTreeSet::new();let mut targets=BTreeSet::new();
        let mut groups=BTreeMap::<(&str,u64),Vec<(usize,usize)>>::new();
        for &(source,target) in routes {
            let a=self.ranges.get(source).ok_or_else(||DataFlowError::Invalid("master copy source index".into()))?;
            let b=self.ranges.get(target).ok_or_else(||DataFlowError::Invalid("master copy target index".into()))?;
            if a.access!=Access::Read || b.access!=Access::Write || a.bytes!=b.bytes || !targets.insert(target) {
                return Err(DataFlowError::Invalid("master copy access/extent/target coverage".into()));
            }
            used.insert(source);used.insert(target);
            groups.entry((&b.location.endpoint,b.location.epoch)).or_default().push((source,target));
        }
        if used.len()!=self.ranges.len() {return Err(DataFlowError::Invalid("unused master copy range".into()));}
        Ok(groups.into_iter().map(|((endpoint,epoch),routes)| {
            let local=endpoint==self.local_endpoint && routes.iter().all(|(source,_)|
                self.ranges[*source].location.endpoint==endpoint && self.ranges[*source].location.epoch==epoch);
            let mut indexes=BTreeMap::new();let mut ranges=Vec::new();let mut pins=Vec::new();
            let routes:Vec<_>=routes.into_iter().map(|(source,target)| {
                let mut index=|original:usize|*indexes.entry(original).or_insert_with(|| {
                    let index=ranges.len();ranges.push(self.ranges[original].clone());
                    if local {pins.push(self.pins[original].retain_for_joined_producer());}index
                });
                (index(source),index(target))
            }).collect();
            let local=local.then(||BackingCopy {pins,routes:routes.iter().map(|&(a,b)|(a,Some(b))).collect()});
            CopyMemberBatch {endpoint:endpoint.into(),epoch,ranges,routes,local}
        }).collect())
    }
    /// # Safety
    /// Outcome covers ALL exposed members' actual physical completion. A failed
    /// submit reply, cancellation or timeout cannot prove that no IO is running.
    pub(crate) unsafe fn finish(mut self,outcome:Completion)->Completion {
        self.exposed=false;
        IoGuard::new(std::mem::take(&mut self.pins)).finish(outcome)
    }
}
impl Drop for RemoteCopyLease {
    fn drop(&mut self) {
        if self.exposed {
            // Reuse the physical uncertainty policy: retain original pins and
            // quarantine their slots, rather than inventing a member slot map.
            drop(IoGuard::new(std::mem::take(&mut self.pins)));
        }
    }
}
impl MemoryPools {
    pub(crate) fn pin_remote_copy(&self,requests:&[(Allocation,Access)])->Result<RemoteCopyLease> {
        if requests.len()>MAX_SLOTS {return Err(DataFlowError::Invalid("remote copy range batch bound".into()));}
        let pins=self.pin_many_for(requests,PinPurpose::RemoteCopy)?;
        let mut bindings=BTreeMap::new();
        for (allocation,_) in requests {
            if !bindings.contains_key(&allocation.location) {
                let pool=self.pool(&allocation.location)?;
                let binding=pool.authority.binding().expect("validated remote master pool");
                if bindings.values().next().is_some_and(|first:&CopyBackingBinding|
                    first.deployment_id!=binding.deployment_id || first.group_id!=binding.group_id) {
                    return Err(DataFlowError::Invalid("remote copy crosses management groups".into()));
                }
                bindings.insert(allocation.location.clone(),binding.clone());
            }
        }
        let ranges=requests.iter().map(|(allocation,access)|CopyBackingRange {
            binding:bindings[&allocation.location].clone(),location:allocation.location.clone(),
            slot:allocation.slot,bytes:allocation.bytes,access:*access,
        }).collect();
        Ok(RemoteCopyLease {pins,ranges,exposed:false,local_endpoint:self.endpoint.clone()})
    }
}

/// Prepared physical work, not a slot reservation or wire capability. Dropping
/// before execution releases backing; after IO starts the shared IoGuard retains
/// unknown completion until the original task reconciles.
pub(crate) struct BackingCopy { pins:Vec<StoragePin>, routes:Vec<(usize,Option<usize>)> }
impl BackingCopy {
    pub(crate) async fn execute(self)->Completion {
        let io=IoGuard::new(self.pins);
        let bounded: Vec<_> = self.routes.iter().map(|&(s, t)| (s, 0usize, t, 0usize, io.pins()[s].key.bytes())).collect();
        let result=device_io::copy_async(io.pins(),&bounded).await;
        io.finish(completion(result))
    }
}
impl MemoryPools {
    /// # Safety
    /// Authenticate the original master task, prove every exact range and access
    /// mode is covered by its live grants, and retain master slot pins until all
    /// members physically drain. Cancellation, timeout and lost replies are not
    /// permission to release those pins. Startup layout identity is not access
    /// authorization. Never call directly from an unauthorised wire request.
    pub(crate) unsafe fn prepare_backing_copy(&self,ranges:&[CopyBackingRange],routes:&[(usize,usize)])->Result<BackingCopy> {
        if routes.is_empty() || routes.len()>MAX_SLOTS {
            return Err(DataFlowError::Invalid("delegated copy route bound".into()));
        }
        let mut used=BTreeSet::new();let mut targets=BTreeSet::new();
        for &(source,target) in routes {
            let a=ranges.get(source).ok_or_else(||DataFlowError::Invalid("delegated copy source index".into()))?;
            let b=ranges.get(target).ok_or_else(||DataFlowError::Invalid("delegated copy target index".into()))?;
            if a.access!=Access::Read || b.access!=Access::Write || a.bytes!=b.bytes || !targets.insert(target) {
                return Err(DataFlowError::Invalid("delegated copy access/extent/target coverage".into()));
            }
            used.insert(source);used.insert(target);
        }
        if used.len()!=ranges.len() {return Err(DataFlowError::Invalid("unused delegated physical range".into()));}
        let pins=unsafe {self.pin_copy_backing(ranges)?};
        Ok(BackingCopy {pins,routes:routes.iter().map(|&(source,target)|(source,Some(target))).collect()})
    }
    /// Whole-batch geometry validation; no allocation, slot state or IO.
    /// # Safety
    /// Same authorization and physical-drain obligations as prepare_backing_copy.
    unsafe fn pin_copy_backing(&self,ranges:&[CopyBackingRange])->Result<Vec<StoragePin>> {
        if ranges.is_empty() || ranges.len()>MAX_SLOTS {
            return Err(DataFlowError::Invalid("delegated physical range batch bound".into()));
        }
        fn master(b:&CopyBackingBinding)->(&str,&str,&str,u64) {(&b.deployment_id,&b.group_id,&b.master_endpoint,b.master_epoch)}
        let original=master(&ranges[0].binding);
        let mut groups=BTreeMap::<&Location,(Arc<PinGroup>,&CopyBackingBinding,Vec<(usize,usize,Access)>)>::new();
        for range in ranges {
            range.binding.validate()?;
            if master(&range.binding)!=original {return Err(DataFlowError::Invalid("delegated batch crosses management owners".into()));}
            let (group,binding,intervals)=match groups.entry(&range.location) {
                std::collections::btree_map::Entry::Occupied(entry)=>entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry)=>{
                    let pool=self.pool(&range.location)?;
                    if !matches!(&pool.authority,SlotAuthority::CopyOnly(expected) if expected==&range.binding) {
                        return Err(DataFlowError::Invalid("delegated backing registration differs".into()));
                    }
                    if !pool.physical.storage.healthy() {return Err(DataFlowError::Quarantined("storage backend".into()));}
                    entry.insert((Arc::new(PinGroup {physical:pool.physical.clone(),pin:PinAuthority::Delegated}),&range.binding,Vec::new()))
                },
            };
            if *binding!=&range.binding {return Err(DataFlowError::Invalid("delegated backing binding changed within batch".into()));}
            let start=range.slot as usize;
            let end=start.checked_add(range.bytes.div_ceil(group.physical.bytes))
                .filter(|end|range.bytes>0 && *end<=group.physical.slots)
                .ok_or_else(||DataFlowError::Invalid("delegated physical range outside backing".into()))?;
            // Exclusion spans whole allocation units. Across tasks the master
            // pins enforce it; this member has no local slot ledger.
            if intervals.iter().any(|(a,b,mode)|start<*b && *a<end && (*mode==Access::Write || range.access==Access::Write)) {
                return Err(DataFlowError::Invalid("overlapping delegated writes or read/write alias".into()));
            }
            intervals.push((start,end,range.access));
        }
        Ok(ranges.iter().map(|range|StoragePin {
            group:groups[&range.location].0.clone(),key:PinExtent::Delegated(range.bytes),slot:range.slot as usize,byte_offset:None,access:range.access,
        }).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{CopyBackingBinding,PhysicalPoolConfig};
    fn binding()->CopyBackingBinding {CopyBackingBinding {deployment_id:"deployment".into(),group_id:"group".into(),
        layout_id:"full".into(),master_endpoint:"master".into(),master_epoch:1}}
    fn range(binding:&CopyBackingBinding,location:&Location,slot:u32,bytes:usize,access:Access)->CopyBackingRange {
        CopyBackingRange {binding:binding.clone(),location:location.clone(),slot,bytes,access}
    }
    fn location(name:&str,storage:StorageMedium)->Location {Location {endpoint:"member".into(),epoch:2,pool:name.into(),storage}}

    #[test]
    fn master_local_binding_keeps_one_arena_and_rejects_changed_registration() {
        let master=MemoryPools::new("master".into(),1).unwrap();
        let loc=Location {endpoint:"master".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let binding=binding();
        master.register_master_backing(loc.clone(),4,8,PhysicalPoolConfig::Host,binding.clone(),None).unwrap();
        let a=master.allocate_batch(&loc,8,1).unwrap().remove(0);
        master.register_master_backing(loc.clone(),4,8,PhysicalPoolConfig::Host,binding.clone(),None).unwrap();
        assert_eq!(master.usage(&loc).unwrap().available,3);
        let mut changed=binding.clone();changed.layout_id="changed".into();
        assert!(master.register_master_backing(loc.clone(),4,8,PhysicalPoolConfig::Host,changed,None).is_err());
        assert!(master.register_copy_backing(loc.clone(),4,8,PhysicalPoolConfig::Host,binding.clone(),None).is_err());
        assert!(master.register_host(loc.clone(),4,8).is_err());
        let pins=master.pin_remote_copy(&[(a.clone(),Access::Read)]).unwrap();
        assert_eq!(pins.ranges()[0].binding,binding);assert!(master.free_batch(&[a.clone()]).is_err());drop(pins);
        master.free_batch(&[a]).unwrap();master.retire(&loc).unwrap();
        let mut wrong=binding.clone();wrong.master_epoch=2;
        assert!(master.register_master_backing(loc.clone(),4,8,PhysicalPoolConfig::Host,wrong,None).is_err());
        master.register_host(loc.clone(),4,8).unwrap();
        let a=master.allocate_batch(&loc,8,1).unwrap().remove(0);
        assert!(master.pin_remote_copy(&[(a.clone(),Access::Read)]).is_err());master.free_batch(&[a]).unwrap();
    }
    #[test]
    fn master_local_io_uses_original_pins_and_still_waits_for_remote_member() {
        use std::task::{Context,Poll,Waker};
        let master=MemoryPools::new("master".into(),1).unwrap();
        let loc=Location {endpoint:"master".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        master.register_master_backing(loc.clone(),4,8,PhysicalPoolConfig::Host,binding(),None).unwrap();
        let local=master.allocate_batch(&loc,8,2).unwrap();
        assert!(matches!(master.write(&local[0],&[7;8]),Completion::Complete));
        let remote=Location {endpoint:"member".into(),epoch:2,..loc.clone()};
        master.register_remote_slots(remote.clone(),4,8,binding()).unwrap();let remote=master.allocate_batch(&remote,8,2).unwrap();
        let all=local.iter().chain(&remote).cloned().collect::<Vec<_>>();
        let requests=all.iter().enumerate().map(|(i,a)|(a.clone(),if i%2==0 {Access::Read} else {Access::Write})).collect::<Vec<_>>();
        let resume=omni_native_runtime::io::Notify::new();
        let lease=master.pin_remote_copy(&requests).unwrap();
        let mut future=Box::pin(unsafe {lease.dispatch(&[(0,1),(2,3)],|batch| {
            let resume=&resume;
            async move {assert_eq!(batch.endpoint,"member","local physical IO must not go to remote dispatcher");resume.notified().await;Completion::Complete}
        })});
        assert!(std::future::Future::poll(future.as_mut(),&mut Context::from_waker(Waker::noop())).is_pending());
        assert!(master.free_group(&all).is_err());resume.notify_one();
        assert!(matches!(omni_native_runtime::task::block_on(future),Completion::Complete));
        let mut bytes=[0;8];master.pin(&local[1],Access::Read).unwrap().read_range(0,&mut bytes).unwrap();assert_eq!(bytes,[7;8]);
        master.free_group(&all).unwrap();
    }

    fn master_group()->(MemoryPools,Vec<Allocation>) {
        let master=MemoryPools::new("master".into(),1).unwrap();let mut allocations=Vec::new();
        for endpoint in ["a","b"] {
            let loc=Location {endpoint:endpoint.into(),epoch:2,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
            master.register_remote_slots(loc.clone(),4,8,binding()).unwrap();
            allocations.extend(master.allocate_batch(&loc,8,2).unwrap());
        }
        (master,allocations)
    }
    fn group_pins(master:&MemoryPools,allocations:&[Allocation])->RemoteCopyLease {
        master.pin_remote_copy(&allocations.iter().enumerate().map(|(i,a)|(a.clone(),
            if i%2==0 {Access::Read} else {Access::Write})).collect::<Vec<_>>()).unwrap()
    }
    #[test]
    fn master_partitions_many_to_many_geometry_without_changing_source_identity() {
        let (master,allocations)=master_group();let lease=group_pins(&master,&allocations);
        // Destination a reads from b, destination b reads from a.
        let batches=lease.member_batches(&[(2,1),(0,3)]).unwrap();
        assert_eq!(batches.len(),2);
        for (batch,(source,target)) in batches.iter().zip([(2,1),(0,3)]) {
            assert_eq!(batch.epoch,2);assert_eq!(batch.endpoint,allocations[target].location.endpoint);
            assert_eq!(batch.routes,[(0,1)]);
            assert_eq!(batch.ranges[0].location,allocations[source].location);
            assert_eq!(batch.ranges[0].slot,allocations[source].slot);
            assert_eq!(batch.ranges[1].location,allocations[target].location);
            assert_eq!(batch.ranges[1].binding,binding());
        }
        drop(lease);master.free_group(&allocations).unwrap();
    }
    #[test]
    fn master_group_join_waits_for_every_member_after_failure_unknown_or_panic() {
        use std::{sync::atomic::{AtomicBool,AtomicUsize,Ordering},task::{Context,Poll,Waker}};
        for mode in 0..4 {
            let (master,allocations)=master_group();let lease=group_pins(&master,&allocations);
            let ready=AtomicBool::new(false);let calls=AtomicUsize::new(0);
            let dispatch=|batch:CopyMemberBatch| {
                calls.fetch_add(1,Ordering::SeqCst);
                let ready=&ready;
                async move {
                    if batch.endpoint=="a" {match mode {
                        1=>return Completion::FailedSafe("safe".into()),
                        2=>return Completion::Unknown("lost reply".into()),
                        3=>panic!("injected member panic"),_=>{},
                    }} else {
                        std::future::poll_fn(|_|if ready.load(Ordering::SeqCst) {Poll::Ready(())} else {Poll::Pending}).await;
                    }
                    Completion::Complete
                }
            };
            let mut future=Box::pin(unsafe {lease.dispatch(&[(0,1),(2,3)],dispatch)});
            let mut cx=Context::from_waker(Waker::noop());
            assert!(std::future::Future::poll(future.as_mut(),&mut cx).is_pending());
            assert_eq!(calls.load(Ordering::SeqCst),2,"early error must not skip another member");
            for a in &allocations {assert!(master.free_batch(&[a.clone()]).is_err());}
            ready.store(true,Ordering::SeqCst);
            let Poll::Ready(result)=std::future::Future::poll(future.as_mut(),&mut cx) else {panic!("members drained")};
            assert!(match mode {0=>matches!(result,Completion::Complete),1=>matches!(result,Completion::FailedSafe(_)),
                _=>matches!(result,Completion::Unknown(_))});drop(future);
            if mode<2 {master.free_group(&allocations).unwrap();}
            else {for a in &allocations {assert!(master.free_batch(&[a.clone()]).is_err());}}
        }
    }
    #[test]
    fn master_group_invalid_routes_never_dispatch_and_abandoned_join_retains_pins() {
        let (master,allocations)=master_group();
        for routes in [vec![],vec![(0,1)],vec![(0,1),(2,1)],vec![(0,1),(2,9)],vec![(1,0),(2,3)]] {
            let lease=group_pins(&master,&allocations);
            let result=omni_native_runtime::task::block_on(unsafe {lease.dispatch(&routes,|_|async {panic!("invalid batch dispatched")})});
            assert!(matches!(result,Completion::FailedSafe(_)));
        }
        // Dropping before polling cannot expose any task.
        drop(unsafe {group_pins(&master,&allocations).dispatch(&[(0,1),(2,3)],|_|std::future::pending::<Completion>())});
        let mut future=Box::pin(unsafe {group_pins(&master,&allocations).dispatch(&[(0,1),(2,3)],|_|std::future::pending::<Completion>())});
        assert!(std::future::Future::poll(future.as_mut(),&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
        drop(future);
        for a in &allocations {assert!(master.free_batch(&[a.clone()]).is_err());}
    }
    #[test]
    fn master_group_join_copies_two_member_backings_and_releases_only_after_real_io() {
        let (master,allocations)=master_group();let mut members=BTreeMap::new();
        for endpoint in ["a","b"] {
            let member=MemoryPools::new(endpoint.into(),2).unwrap();
            let loc=&allocations[if endpoint=="a" {0} else {2}].location;
            member.register_copy_backing(loc.clone(),4,8,PhysicalPoolConfig::Host,binding(),None).unwrap();
            members.insert(endpoint.to_string(),member);
        }
        for (i,a) in allocations.iter().enumerate().filter(|(i,_)|i%2==0) {
            let mut original=master.pin_remote_copy(&[(a.clone(),Access::Write)]).unwrap();original.expose().unwrap();
            let pins=unsafe {members[&a.location.endpoint].pin_copy_backing(original.ranges())}.unwrap();
            pins[0].write_range(0,&[i as u8+1;8]).unwrap();drop(pins);
            unsafe {original.finish(Completion::Complete)};
        }
        let lease=group_pins(&master,&allocations);
        let result=omni_native_runtime::task::block_on(unsafe {lease.dispatch(&[(0,1),(2,3)],|batch| {
            let member=&members[&batch.endpoint];
            async move {match member.prepare_backing_copy(&batch.ranges,&batch.routes) {
                Ok(copy)=>copy.execute().await,Err(error)=>Completion::FailedSafe(error.to_string()),
            }}
        })});
        assert!(matches!(result,Completion::Complete));
        for (i,a) in allocations.iter().enumerate().filter(|(i,_)|i%2==1) {
            let mut original=master.pin_remote_copy(&[(a.clone(),Access::Read)]).unwrap();original.expose().unwrap();
            let pins=unsafe {members[&a.location.endpoint].pin_copy_backing(original.ranges())}.unwrap();let mut bytes=[0;8];
            pins[0].read_range(0,&mut bytes).unwrap();assert_eq!(bytes,[i as u8;8]);drop(pins);
            unsafe {original.finish(Completion::Complete)};
        }
        master.free_group(&allocations).unwrap();
        for (endpoint,member) in members {let loc=&allocations[if endpoint=="a" {0} else {2}].location;member.retire(loc).unwrap();master.retire(loc).unwrap();}
    }

    #[test]
    fn copy_only_execution_uses_master_pins_and_member_backing_without_allocators() {
        for file in [false,true] {roundtrip(file,None);}
    }
    #[test]
    #[ignore="requires a real CUDA device; execute explicitly"]
    fn copy_only_device_execution_reuses_native_dma_fences() {roundtrip(false,Some(0));}

    fn roundtrip(file:bool,device:Option<u32>) {
        let dir=tempfile::tempdir().unwrap();let binding=binding();
        let master=Arc::new(MemoryPools::new("master".into(),1).unwrap());
        let member=Arc::new(MemoryPools::new("member".into(),2).unwrap());
        let host=StorageMedium::Host {numa:None,pinned:false};
        let source=location("source",host.clone());
        let target=location("target",if let Some(device)=device {StorageMedium::Device {device}} else if file {StorageMedium::File {volume:"cold".into()}} else {host});
        let mut target_binding=binding.clone();target_binding.layout_id="canonical-target".into();
        for (loc,binding) in [(&source,&binding),(&target,&target_binding)] {
            master.register_remote_slots(loc.clone(),4,8,binding.clone()).unwrap();
            let config=match loc.storage {StorageMedium::Device {..}=>PhysicalPoolConfig::Device {kind:crate::memory::DeviceKind::Cuda},
                StorageMedium::File {..}=>PhysicalPoolConfig::File {directory:dir.path().into(),durability:FileDurability::SyncData},
                _=>PhysicalPoolConfig::Host};
            member.register_copy_backing(loc.clone(),4,8,config,binding.clone(),None).unwrap();
        }
        let a=master.allocate_batch(&source,8,1).unwrap().remove(0);
        let b=master.allocate_batch(&target,8,1).unwrap().remove(0);
        {
            let mut original=master.pin_remote_copy(&[(a.clone(),Access::Write)]).unwrap();
            original.expose().unwrap();
            let pin=unsafe {member.pin_copy_backing(original.ranges())}.unwrap();
            pin[0].write_range(0,&[11,22,33,44,55,66,77,88]).unwrap();drop(pin);
            assert!(matches!(unsafe {original.finish(Completion::Complete)},Completion::Complete));
        }
        let original=master.pin_remote_copy(&[(a.clone(),Access::Read),(b.clone(),Access::Write)]).unwrap();
        let ranges=original.ranges().to_vec();
        let work=unsafe {member.prepare_backing_copy(&ranges,&[(0,1)])}.unwrap();
        assert!(member.allocate_batch(&target,8,1).is_err());assert!(member.usage(&target).is_err());
        assert!(member.events.ticket(&target).is_none());
        assert!(matches!(member.retire(&target),Err(DataFlowError::Busy(_))));
        assert!(matches!(master.free_batch(&[b.clone()]),Err(DataFlowError::Busy(_))));
        drop(work); // Unsubmitted preparation holds backing, never slot state.
        use crate::global_param::transfers::{PhysicalTransfers,TransferLimits,TransferStatus};
        let store=Arc::new(crate::global_param::replicas::ReplicaStore::new(Arc::new(crate::global_param::local_transport::LocalTransport::default())));
        let limits=TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:64,max_active_bytes:1024,aging_ms:1000};
        let scheduler=Arc::new(PhysicalTransfers::new(19,store.clone(),limits.clone()).unwrap());
        let owner=scheduler.open_owner().unwrap();
        struct Dispatch {scheduler:Arc<PhysicalTransfers>,owner:crate::lifecycle::OwnerToken,member:Arc<MemoryPools>}
        impl crate::global_param::transfers::MasterCopyDispatch for Dispatch {
            fn identity(&self)->Result<serde_json::Value> {Ok(serde_json::json!({"endpoint":"member","epoch":2}))}
            fn dispatch(&self,batch:CopyMemberBatch)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send+'_>> {
                Box::pin(async move {
                    assert_eq!(batch.endpoint,"member");assert_eq!(batch.epoch,2);
                    if let Err(error)=unsafe {self.scheduler.submit_backing_copy(self.owner,7,1,self.member.clone(),batch.ranges,batch.routes)} {
                        return Completion::Unknown(error.to_string());
                    }
                    match self.scheduler.wait_request_selected(self.owner,7,&[1]).await {
                        Ok(reports)=>match &reports[0].status {
                            TransferStatus::NativeOperation {receipt,..}=>{assert_eq!(receipt["copied"],1);Completion::Complete},
                            TransferStatus::Failed {error,quarantined:false}=>Completion::FailedSafe(error.clone()),
                            status=>Completion::Unknown(format!("unexpected member result: {status:?}")),
                        },Err(error)=>Completion::Unknown(error.to_string()),
                    }
                })
            }
        }
        // Real master admission obtains pins; a separate member request owns
        // physical IO and its native notification. Neither observer owns slots.
        drop(original);
        let master_store=Arc::new(crate::global_param::replicas::ReplicaStore::new(master.clone()));
        let master_scheduler=PhysicalTransfers::new(20,master_store,limits).unwrap();let master_owner=master_scheduler.open_owner().unwrap();
        unsafe {master_scheduler.submit_master_copy(master_owner,7,1,
            vec![(a.clone(),Access::Read),(b.clone(),Access::Write)],vec![(0,1)],vec![],
            Arc::new(Dispatch {scheduler:scheduler.clone(),owner,member:member.clone()}))}.unwrap();
        let reports=omni_native_runtime::task::block_on(master_scheduler.wait_request_selected(master_owner,7,&[1])).unwrap();
        assert!(matches!(reports[0].status,TransferStatus::NativeOperation {..}),"{reports:?}");
        let mut verification=master.pin_remote_copy(&[(b.clone(),Access::Read)]).unwrap();verification.expose().unwrap();
        let pin=unsafe {member.pin_copy_backing(&[range(&target_binding,&target,b.slot,8,Access::Read)])}.unwrap();
        let mut bytes=[0;8];
        if device.is_some() {device_io::read(&pin[0],&mut bytes).unwrap();} else {pin[0].read_range(0,&mut bytes).unwrap();}
        assert_eq!(bytes,[11,22,33,44,55,66,77,88]);drop(pin);
        assert!(matches!(unsafe {verification.finish(Completion::Complete)},Completion::Complete));
        master.free_batch(&[a]).unwrap();master.free_batch(&[b]).unwrap();
        for loc in [&source,&target] {member.retire(loc).unwrap();master.retire(loc).unwrap();}
        // A completed replay observes the original receipt even after the old
        // physical backing is gone; it must never prepare or copy a second time.
        let replay=unsafe {scheduler.submit_backing_copy(owner,7,1,member.clone(),ranges.clone(),vec![(0,1)])}.unwrap();
        assert!(matches!(replay[0].status,TransferStatus::NativeOperation {..}));
        assert!(unsafe {scheduler.submit_backing_copy(owner,7,1,member,ranges,vec![(1,0)])}.is_err());
        assert!(scheduler.release_request(owner,7).unwrap());scheduler.close_owner(owner).unwrap();
        assert!(master_scheduler.release_request(master_owner,7).unwrap());master_scheduler.close_owner(master_owner).unwrap();
    }

    #[test]
    fn delegated_batch_rejects_bad_binding_bounds_and_aliases_without_retaining_backing() {
        let member=MemoryPools::new("member".into(),2).unwrap();let binding=binding();
        let loc=location("host",StorageMedium::Host {numa:None,pinned:false});
        member.register_copy_backing(loc.clone(),4,8,PhysicalPoolConfig::Host,binding.clone(),None).unwrap();
        let r=|slot,bytes,access|range(&binding,&loc,slot,bytes,access);
        for ranges in [vec![],vec![r(4,1,Access::Read)],vec![r(0,0,Access::Read)],vec![r(0,usize::MAX,Access::Read)],
            vec![r(0,9,Access::Read),r(1,8,Access::Write)],vec![r(0,8,Access::Write),r(0,8,Access::Write)]] {
            assert!(unsafe {member.pin_copy_backing(&ranges)}.is_err());
        }
        let mut other=binding.clone();other.master_epoch+=1;
        assert!(unsafe {member.pin_copy_backing(&[range(&other,&loc,0,8,Access::Read)])}.is_err());
        let valid=vec![r(0,8,Access::Read),r(1,8,Access::Write)];
        for routes in [vec![],vec![(0,2)],vec![(1,0)],vec![(0,1),(0,1)]] {
            assert!(unsafe {member.prepare_backing_copy(&valid,&routes)}.is_err());
        }
        assert!(unsafe {member.prepare_backing_copy(&[r(0,8,Access::Read),r(1,7,Access::Write)],&[(0,1)])}.is_err());
        assert!(unsafe {member.prepare_backing_copy(&[r(0,8,Access::Read),r(1,8,Access::Write),r(2,8,Access::Read)],&[(0,1)])}.is_err());
        // An unstarted valid preparation is reversible and owns no slot state.
        drop(unsafe {member.prepare_backing_copy(&valid,&[(0,1)])}.unwrap());
        member.retire(&loc).unwrap();
    }
    #[test]
    fn unknown_delegated_io_retains_backing_without_installing_slot_authority() {
        let member=MemoryPools::new("member".into(),2).unwrap();let binding=binding();
        let loc=location("unknown",StorageMedium::Host {numa:None,pinned:false});
        member.register_copy_backing(loc.clone(),1,8,PhysicalPoolConfig::Host,binding.clone(),None).unwrap();
        let pins=unsafe {member.pin_copy_backing(&[range(&binding,&loc,0,8,Access::Write)])}.unwrap();
        let io=IoGuard::new(pins);
        assert!(matches!(io.finish(Completion::Unknown("lost actual completion".into())),Completion::Unknown(_)));
        assert!(matches!(member.retire(&loc),Err(DataFlowError::Busy(_))));
        assert!(member.allocate_batch(&loc,8,1).is_err());assert!(member.events.ticket(&loc).is_none());
    }
    #[test]
    fn failed_late_member_drops_earlier_backing_and_rejects_local_allocator_bypass() {
        let member=MemoryPools::new("member".into(),2).unwrap();let binding=binding();
        let a=location("a",StorageMedium::Host {numa:None,pinned:false});
        let b=location("b",StorageMedium::Host {numa:None,pinned:false});
        member.register_copy_backing(a.clone(),2,8,PhysicalPoolConfig::Host,binding.clone(),None).unwrap();
        member.register_host(b.clone(),2,8).unwrap();
        let ranges=[range(&binding,&a,0,8,Access::Read),range(&binding,&b,0,8,Access::Write)];
        assert!(unsafe {member.prepare_backing_copy(&ranges,&[(0,1)])}.is_err());
        let mut changed=range(&binding,&a,1,8,Access::Read);changed.binding.layout_id="different".into();
        assert!(unsafe {member.pin_copy_backing(&[ranges[0].clone(),changed.clone()])}.is_err());
        changed.binding=binding.clone();changed.binding.group_id="different".into();
        assert!(unsafe {member.pin_copy_backing(&[ranges[0].clone(),changed])}.is_err());
        member.retire(&a).unwrap();member.retire(&b).unwrap();
    }

    #[test]
    fn master_projection_covers_multiple_members_and_drops_unsubmitted_pins() {
        let master=MemoryPools::new("master".into(),1).unwrap();let first=binding();
        let a=location("a",StorageMedium::Host {numa:None,pinned:false});
        let mut b=location("b",StorageMedium::File {volume:"cold".into()});b.endpoint="second-member".into();b.epoch=3;
        let mut second=first.clone();second.layout_id="shared-cpu-ssd".into();
        master.register_remote_slots(a.clone(),2,8,first.clone()).unwrap();
        master.register_remote_slots(b.clone(),2,16,second.clone()).unwrap();
        let aa=master.allocate_batch(&a,8,1).unwrap().remove(0);
        let bb=master.allocate_batch(&b,16,1).unwrap().remove(0);
        let requests=[(aa.clone(),Access::Read),(bb.clone(),Access::Write)];
        let lease=master.pin_remote_copy(&requests).unwrap();
        assert_eq!(lease.ranges().len(),2);
        assert_eq!(lease.ranges()[0].binding,first);assert_eq!(lease.ranges()[1].binding,second);
        assert_eq!(lease.ranges()[0].location,a);assert_eq!(lease.ranges()[1].location,b);
        assert_eq!(lease.ranges()[1].bytes,16);assert_eq!(lease.ranges()[1].slot,bb.slot);
        assert!(master.pin(&aa,Access::Read).is_err(),"master cannot turn remote geometry into local IO");
        assert!(matches!(master.free_group(&[aa.clone(),bb.clone()]),Err(DataFlowError::Busy(_))));
        assert!(matches!(master.retire(&a),Err(DataFlowError::Busy(_))));
        drop(lease);
        for outcome in [Completion::Complete,Completion::FailedSafe("all members physically drained".into())] {
            let mut lease=master.pin_remote_copy(&requests).unwrap();lease.expose().unwrap();
            assert!(lease.expose().is_err());
            assert!(!matches!(unsafe {lease.finish(outcome)},Completion::Unknown(_)));
        }
        master.free_group(&[aa,bb]).unwrap();master.retire(&a).unwrap();master.retire(&b).unwrap();
    }
    #[test]
    fn master_projection_rejects_stale_forged_cross_group_and_wrong_master_ranges() {
        let master=MemoryPools::new("master".into(),1).unwrap();let binding=binding();
        let a=location("a",StorageMedium::Host {numa:None,pinned:false});
        let b=location("b",a.storage.clone());
        let foreign=location("foreign-master",a.storage.clone());
        let local=Location {endpoint:"master".into(),epoch:1,pool:"local".into(),storage:a.storage.clone()};
        master.register_remote_slots(a.clone(),2,8,binding.clone()).unwrap();
        let mut other=binding.clone();other.group_id="other-group".into();
        master.register_remote_slots(b.clone(),2,8,other).unwrap();
        let mut other=binding.clone();other.master_epoch=2;
        assert!(master.register_remote_slots(foreign.clone(),2,8,other.clone()).is_err());
        let foreign_master=MemoryPools::new("different-master".into(),2).unwrap();other.master_endpoint="different-master".into();
        foreign_master.register_remote_slots(a.clone(),2,8,other).unwrap();
        master.register_host(local.clone(),2,8).unwrap();
        let aa=master.allocate_batch(&a,8,1).unwrap().remove(0);
        let bb=master.allocate_batch(&b,8,1).unwrap().remove(0);
        let ff=foreign_master.allocate_batch(&a,8,1).unwrap().remove(0);
        let ll=master.allocate_batch(&local,8,1).unwrap().remove(0);
        for second in [&bb,&ff,&ll] {
            assert!(master.pin_remote_copy(&[(aa.clone(),Access::Read),(second.clone(),Access::Write)]).is_err());
            // Every failed whole batch returns pins taken from its earlier pool.
            drop(master.pin_remote_copy(&[(aa.clone(),Access::Write)]).unwrap());
        }
        for field in 0..4 {
            let mut forged=aa.clone();match field {0=>forged.slot+=1,1=>forged.generation+=1,
                2=>forged.bytes+=1,_=>forged.location=b.clone()};
            assert!(master.pin_remote_copy(&[(forged,Access::Read)]).is_err());
        }
        assert!(master.pin_remote_copy(&[(aa.clone(),Access::Read),(aa.clone(),Access::Write)]).is_err());
        master.free_batch(&[aa.clone()]).unwrap();
        let next=master.allocate_batch(&a,8,1).unwrap().remove(0);
        assert!(master.pin_remote_copy(&[(aa,Access::Read)]).is_err());
        master.free_batch(&[next]).unwrap();
        foreign_master.free_batch(&[ff]).unwrap();foreign_master.retire(&a).unwrap();
        for allocation in [bb,ll] {master.free_batch(&[allocation]).unwrap();}
        for location in [a,b,local] {master.retire(&location).unwrap();}
    }
    #[test]
    fn exposed_master_projection_never_frees_slots_on_unknown_or_abandonment() {
        for abandon in [false,true] {
            let master=MemoryPools::new("master".into(),1).unwrap();let a=location("a",StorageMedium::Host {numa:None,pinned:false});
            master.register_remote_slots(a.clone(),2,8,binding()).unwrap();
            let allocations=master.allocate_batch(&a,8,2).unwrap();
            let mut lease=master.pin_remote_copy(&[(allocations[0].clone(),Access::Write)]).unwrap();lease.expose().unwrap();
            if abandon {drop(lease);} else {
                assert!(matches!(unsafe {lease.finish(Completion::Unknown("missing member completion".into()))},Completion::Unknown(_)));
            }
            assert!(matches!(master.free_batch(&allocations[..1]),Err(DataFlowError::Quarantined(_))));
            master.free_batch(&allocations[1..]).unwrap();
            assert_eq!(master.usage(&a).unwrap().available,1,"unrelated slots remain usable");
            assert!(matches!(master.retire(&a),Err(DataFlowError::Busy(_))));
        }
    }

}
