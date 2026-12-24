//! Backing mapping ownership is independent of slot leases and IO pins.
use super::*;
use std::fs::File;
use std::{os::unix::net::UnixStream,task::Poll};

pub enum PoolDescriptor {
    Host {file:File,bytes:usize,page_bytes:usize},
    Device(crate::memory::DevicePoolDescriptor),
}
pub struct PoolMapping {pool:Option<Arc<PhysicalBacking>>,exposed:bool}
impl PoolMapping {
    /// # Safety
    /// Only pass to a trusted rank paired with a live owner channel. Mapping
    /// grants no access: every CPU/GPU access still requires leased slot pins.
    /// Retain this owner until the importer has closed its mapping and all IO
    /// has actual completion evidence. EOF alone is not that evidence.
    pub unsafe fn export(&mut self)->Result<PoolDescriptor> {
        let pool=self.pool.as_ref().ok_or_else(||DataFlowError::Stale("retired pool mapping".into()))?;
        let descriptor=if let Some(file)=pool.storage.host_file() {
            PoolDescriptor::Host {file:file.try_clone()?,bytes:pool.slots*pool.bytes,page_bytes:pool.bytes}
        } else if let Some(device)=pool.storage.device_io() {
            PoolDescriptor::Device(device.pool_descriptor(pool.slots)?)
        } else {return Err(DataFlowError::Invalid("pool backing has no native mapping".into()));};
        self.exposed=true;Ok(descriptor)
    }
    /// # Safety
    /// Trusted importer has closed its mapping after draining every access.
    /// Request cancellation, elapsed time, EOF and dropped reply are insufficient.
    pub unsafe fn retire(&mut self) {self.exposed=false;self.pool.take();}
}
impl Drop for PoolMapping {
    fn drop(&mut self) {if self.exposed {if let Some(pool)=self.pool.take() {std::mem::forget(pool);}}}
}
/// A long-lived pool import monitored by the existing native watcher. It pins
/// only backing, leaves all slots allocatable, and never occupies an IO worker.
pub struct PoolGrant {mapping:PoolMapping,channel:Option<omni_native_runtime::io::unix::CompletionRead>,outcome:Option<super::super::ProducerOutcome>,cancelled:bool}
impl PoolGrant {
    pub fn new(mapping:PoolMapping)->Self {Self {mapping,channel:None,outcome:None,cancelled:false}}
    pub fn export(&mut self,channel:UnixStream)->Result<PoolDescriptor> {
        if self.channel.is_some() || self.outcome.is_some() || self.cancelled {
            return Err(DataFlowError::Stale("pool grant already attached or cancelled".into()));
        }
        let channel=omni_native_runtime::io::unix::CompletionRead::new(channel,b"D")?;
        // The service supplies this grant's private, authenticated rank channel.
        let descriptor=unsafe {self.mapping.export()?};self.channel=Some(channel);Ok(descriptor)
    }
    pub fn cancel(&mut self) {self.cancelled=true;}
    pub fn poll(&mut self)->Poll<super::super::ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<super::super::ProducerOutcome> {
        use super::super::ProducerOutcome;
        if let Some(outcome)=&self.outcome {return Poll::Ready(outcome.clone());}
        let outcome=if let Some(channel)=&mut self.channel {
            match cx.future(channel) {
                Poll::Pending=>return Poll::Pending,
                Poll::Ready(Ok(()))=>{unsafe {self.mapping.retire();}if self.cancelled {ProducerOutcome::Cancelled} else {ProducerOutcome::Complete}},
                Poll::Ready(Err(_))=>ProducerOutcome::Unknown("pool importer disconnected without confirmed close".into()),
            }
        } else if self.cancelled {ProducerOutcome::Cancelled} else {return Poll::Pending;};
        self.outcome=Some(outcome.clone());Poll::Ready(outcome)
    }
}
impl MemoryPools {
    pub fn map_pool(&self,location:&Location)->Result<PoolMapping> {
        let pool=self.pool(location)?;
        if pool.physical.storage.host_file().is_none() && pool.physical.storage.device_io().is_none() {
            return Err(DataFlowError::Invalid("pool backing has no native mapping".into()));
        }
        Ok(PoolMapping {pool:Some(pool.physical.clone()),exposed:false})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn explicit_retirement_requires_mapping_and_slot_release_then_reuses_capacity_with_new_generation() {
        let pools=MemoryPools::default();let location=Location {endpoint:"local".into(),epoch:1,pool:"model".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),2,8).unwrap();
        let old=pools.allocate_batch(&location,8,1).unwrap();
        assert!(matches!(pools.retire(&location),Err(DataFlowError::Busy(_))));
        pools.free_batch(&old).unwrap();
        let mapping=pools.map_pool(&location).unwrap();
        assert!(matches!(pools.retire(&location),Err(DataFlowError::Busy(_))));
        drop(mapping);pools.retire(&location).unwrap();pools.retire(&location).unwrap();
        assert!(pools.usage(&location).is_err());
        pools.register_host(location.clone(),3,16).unwrap();
        let new=pools.allocate_batch(&location,16,3).unwrap();
        assert!(new.iter().all(|a|a.generation>old[0].generation));
        assert!(pools.read(&old[0]).is_err());
        pools.free_batch(&new).unwrap();pools.retire(&location).unwrap();
        pools.generation_floor.store(u64::MAX,std::sync::atomic::Ordering::Release);
        assert!(matches!(pools.register_host(location,1,8),Err(DataFlowError::Exhausted(_))));
    }
    #[test]
    fn mapping_owns_backing_without_retaining_slot_authority() {
        let pools=MemoryPools::default();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"mapped".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),2,8).unwrap();
        let pool=pools.pool(&location).unwrap();
        let authority=Arc::downgrade(&pool);
        let backing=Arc::downgrade(&pool.physical);
        let mut mapping=pools.map_pool(&location).unwrap();
        assert_eq!(Arc::strong_count(&pool),2); // Registry and this test, not mapping.
        assert_eq!(Arc::strong_count(&pool.physical),2);
        drop(pool);drop(pools);
        assert!(authority.upgrade().is_none());
        assert!(backing.upgrade().is_some());
        // No importer was exposed, so retirement needs no external IO fence.
        unsafe {mapping.retire();}
        assert!(backing.upgrade().is_none());
    }
    #[test]
    fn io_retains_physical_backing_and_original_pin_without_pool_allocator() {
        let pools=MemoryPools::default();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"io".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),2,8).unwrap();
        let allocation=pools.allocate_batch(&location,8,1).unwrap().remove(0);
        let pool=pools.pool(&location).unwrap();let authority=Arc::downgrade(&pool);
        let backing=Arc::downgrade(&pool.physical);
        let pin=pools.pin(&allocation,Access::Write).unwrap();
        assert_eq!(Arc::strong_count(&pool),2);
        assert!(matches!(pools.free_batch(&[allocation]),Err(DataFlowError::Busy(_))));
        assert!(matches!(pools.retire(&location),Err(DataFlowError::Busy(_))));
        drop(pool);drop(pools);
        assert!(authority.upgrade().is_none());
        pin.write_range(0,&[17;8]).unwrap();
        let mut bytes=[0;8];pin.read_range(0,&mut bytes).unwrap();assert_eq!(bytes,[17;8]);
        assert!(backing.upgrade().is_some());
        drop(pin);assert!(backing.upgrade().is_none());
    }
    #[test]
    fn persistent_host_mapping_keeps_backing_without_consuming_or_pinning_slots() {
        let pools=MemoryPools::default();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"mapped".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),300,8).unwrap();
        let mut grant=PoolGrant::new(pools.map_pool(&location).unwrap());
        let (server,mut client)=UnixStream::pair().unwrap();
        let PoolDescriptor::Host {file,bytes,page_bytes}=grant.export(server).unwrap() else {panic!("Host descriptor")};
        assert_eq!(page_bytes,8);
        let mut imported=unsafe {crate::memory::ImportedHostPool::open(file,bytes).unwrap()};
        let allocations=pools.allocate_batch(&location,8,300).unwrap();
        let pin=pools.pin(&allocations[299],Access::Write).unwrap();
        unsafe {std::ptr::write_bytes((imported.address().unwrap()+299*8) as *mut u8,73,8);}
        drop(pin);
        assert_eq!(pools.read(&allocations[299]).unwrap(),vec![73;8]);
        pools.free_batch(&allocations).unwrap();
        assert!(matches!(grant.poll(),Poll::Pending));
        grant.cancel();assert!(matches!(grant.poll(),Poll::Pending));
        unsafe {imported.close().unwrap();}client.write_all(b"D").unwrap();
        assert_eq!(crate::memory::await_poll(||grant.poll()),crate::memory::ProducerOutcome::Cancelled);
        assert_eq!(pools.allocate_batch(&location,8,300).unwrap().len(),300);
    }
    #[test]
    fn pool_mapping_eof_is_unknown_without_revoking_independent_slots() {
        let pools=MemoryPools::default();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"mapped".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),2,8).unwrap();
        let mut grant=PoolGrant::new(pools.map_pool(&location).unwrap());
        let (server,client)=UnixStream::pair().unwrap();drop(grant.export(server).unwrap());drop(client);
        assert!(matches!(crate::memory::await_poll(||grant.poll()),crate::memory::ProducerOutcome::Unknown(_)));
        let all=pools.allocate_batch(&location,8,2).unwrap();pools.free_batch(&all).unwrap();
        drop(grant);
        // EOF leaves the importer lifetime unknown, even after logical slots
        // are free. Retiring or replacing that physical backing is unsafe.
        assert!(matches!(pools.retire(&location),Err(DataFlowError::Busy(_))));
    }
}
