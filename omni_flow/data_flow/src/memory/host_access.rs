//! CPU tensor grants retain actual slot pins until local join or peer close.
//! Imported grants may participate in the owned native batch-copy contract:
//! retain the original grant until every reader reports its actual physical join.
//! Bare views never authorize asynchronous CUDA/RDMA or early D acknowledgement.
use super::{Completion,ProducerOutcome,io::IoGuard,pool::StoragePin};
use crate::types::{DataFlowError,Result};
use std::{collections::HashMap,fs::File,os::unix::{fs::MetadataExt,net::UnixStream},task::Poll};

#[derive(Clone,Copy,Debug)]
pub struct HostView {pub address:usize,pub bytes:usize}
pub struct HostIpcView {pub file:File,pub offset:usize,pub bytes:usize,pub pool_bytes:usize,pub pool:Option<String>}
pub struct HostIpcDescriptor {pub fence_protocol:u32,pub read_only:bool,pub views:Vec<HostIpcView>}

pub struct HostWrite {
    prepared:Option<Vec<StoragePin>>,active:Option<IoGuard>,views:Vec<HostView>,read_only:bool,
    remote:Option<omni_native_runtime::io::unix::CompletionRead>,cancelled:bool,outcome:Option<ProducerOutcome>,
    retain_complete:bool,
}
impl HostWrite {
    pub(crate) fn completed_read(&self,index:usize)->Result<super::CompletedRead> {
        if self.cancelled {return Err(DataFlowError::Cancelled);}
        let pins=self.prepared.as_deref().or_else(||self.active.as_ref().map(IoGuard::pins))
            .ok_or_else(||DataFlowError::Stale("producer pins already released".into()))?;
        let pin=pins.get(index).ok_or_else(||DataFlowError::Invalid("completed tensor index".into()))?;
        Ok(super::CompletedRead::host(pin))
    }
    pub(crate) fn joined_participant(&self)->Result<Self> {
        if self.cancelled || self.outcome.is_some() || self.remote.is_some() {
            return Err(DataFlowError::Invalid("Host participant declaration after exposure".into()));
        }
        let pins=self.prepared.as_ref().ok_or_else(||DataFlowError::Invalid("Host grant already exposed".into()))?;
        Ok(Self::new(pins.iter().map(StoragePin::retain_for_joined_producer).collect(),self.views.clone(),self.read_only))
    }
    pub(crate) fn completion_fence()->Self {Self::new(vec![],vec![],false)}
    pub(super) fn new(pins:Vec<StoragePin>,views:Vec<HostView>,read_only:bool)->Self {
        Self {prepared:Some(pins),active:None,views,read_only,remote:None,cancelled:false,outcome:None,retain_complete:false}
    }
    pub(crate) fn retain_completed_pins(&mut self) {self.retain_complete=true;}
    pub(crate) fn release_completed_pins(&mut self) {
        if matches!(self.outcome,Some(ProducerOutcome::Complete|ProducerOutcome::Cancelled)) {
            if let Some(active)=self.active.take() {active.finish(Completion::Complete);}
        }
    }
    pub fn export_ipc(&mut self,channel:UnixStream)->Result<HostIpcDescriptor> {
        if self.cancelled || self.outcome.is_some() {return Err(DataFlowError::Cancelled);}
        let pins=self.prepared.as_ref().ok_or_else(||DataFlowError::Stale("Host grant already exposed".into()))?;
        let views=pins.iter().map(|pin| {
            let (file,offset,pool_bytes,pool_name)=pin.host_export()?;let bytes=pin.host_view()?.bytes;
            Ok(HostIpcView {file,offset,bytes,pool_bytes,pool:(!pool_name.is_empty()).then_some(pool_name)})
        }).collect::<Result<Vec<_>>>()?;
        let channel=omni_native_runtime::io::unix::CompletionRead::new(channel,b"D")?;
        self.active=Some(IoGuard::new(self.prepared.take().unwrap()));self.remote=Some(channel);
        Ok(HostIpcDescriptor {fence_protocol:if views.is_empty() {1}else{0},read_only:self.read_only,views})
    }
    /// # Safety
    /// Every access is synchronous CPU work within these ranges. Join all CPU
    /// users before finish; no derived pointer may survive finish or Drop.
    pub unsafe fn views(&mut self)->Result<&[HostView]> {
        if self.cancelled || self.outcome.is_some() {return Err(DataFlowError::Cancelled);}
        if self.remote.is_some() {return Err(DataFlowError::Invalid("Host grant exported remotely".into()));}
        if let Some(pins)=self.prepared.take() {self.active=Some(IoGuard::new(pins));}
        Ok(&self.views)
    }
    /// # Safety
    /// Every CPU user and derived view has stopped; this cannot fence DMA.
    pub unsafe fn finish(&mut self)->Result<()> {
        if self.remote.is_some() || self.active.is_none() || self.outcome.is_some() {
            return Err(DataFlowError::Invalid("Host grant completion order".into()));
        }
        self.complete(if self.cancelled {ProducerOutcome::Cancelled} else {ProducerOutcome::Complete});Ok(())
    }
    pub fn cancel(&mut self) {
        self.cancelled=true;
        if self.prepared.take().is_some() {self.outcome=Some(ProducerOutcome::Cancelled);}
    }
    pub fn poll(&mut self)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {
        if let Some(outcome)=&self.outcome {return Poll::Ready(if self.cancelled && *outcome==ProducerOutcome::Complete {ProducerOutcome::Cancelled} else {outcome.clone()});}
        let Some(channel)=&mut self.remote else {return Poll::Pending;};
        let outcome=match cx.future(channel) {
            Poll::Pending=>return Poll::Pending,
            Poll::Ready(Ok(()))=>if self.cancelled {ProducerOutcome::Cancelled} else {ProducerOutcome::Complete},
            Poll::Ready(Err(_))=>ProducerOutcome::Unknown("Host peer disappeared without closing all CPU views".into()),
        };
        self.complete(outcome.clone());Poll::Ready(outcome)
    }
    fn complete(&mut self,outcome:ProducerOutcome) {
        if self.read_only && matches!(outcome,ProducerOutcome::Unknown(_)) {
            if let Some(active)=self.active.take() {active.retain_unknown_read();}
            self.outcome=Some(outcome);return;
        }
        let completion=match &outcome {ProducerOutcome::Unknown(s)=>Completion::Unknown(s.clone()),_=>Completion::Complete};
        if !self.retain_complete || outcome!=ProducerOutcome::Complete {
            if let Some(active)=self.active.take() {active.finish(completion);}
        }
        self.outcome=Some(outcome);
    }
}
impl Drop for HostWrite {fn drop(&mut self) {self.release_completed_pins();}}
pub struct HostRead {inner:HostWrite}
impl HostRead {
    pub(crate) fn requires_quarantine(&self)->bool {
        self.inner.active.is_some() || matches!(self.inner.outcome,Some(ProducerOutcome::Unknown(_)))
    }

    pub(crate) fn merge_prepared(mut readers:Vec<Self>)->Result<Self> {
        if readers.is_empty() || readers.iter().any(|r|r.inner.prepared.is_none()) {return Err(DataFlowError::Invalid("reader merge requires unexposed grants".into()));}
        let mut pins=vec![];let mut views=vec![];
        for reader in &mut readers {pins.extend(reader.inner.prepared.take().unwrap());views.extend_from_slice(&reader.inner.views);}
        Ok(Self::new(HostWrite::new(pins,views,true)))
    }

    pub(super) fn new(inner:HostWrite)->Self {Self {inner}}
    pub fn export_ipc(&mut self,channel:UnixStream)->Result<HostIpcDescriptor> {self.inner.export_ipc(channel)}
    /// # Safety
    /// Read only, CPU only; all users must join before finish.
    pub unsafe fn views(&mut self)->Result<&[HostView]> {self.inner.views()}
    /// # Safety
    /// All borrowed CPU views are dead and all users joined.
    pub unsafe fn finish(&mut self)->Result<()> {self.inner.finish()}
    pub fn cancel(&mut self) {self.inner.cancel();}
    pub fn poll(&mut self)->Poll<ProducerOutcome> {crate::memory::poll_unobserved(|cx|self.poll_with(cx))}
    pub(crate) fn poll_with(&mut self,cx:&mut crate::memory::PollContext<'_>)->Poll<ProducerOutcome> {self.inner.poll_with(cx)}
}

pub struct ImportedHostWrite {mappings:Vec<super::ImportedHostPool>,retained:Vec<std::sync::Arc<dyn std::any::Any+Send+Sync>>,views:Vec<HostView>,channel:UnixStream,closed:bool,closing:bool}
impl ImportedHostWrite {
    /// # Safety
    /// Mapping is retained by its original MM registration owner. It grants no
    /// slot rights: every range below must come from this live original grant.
    pub unsafe fn open_mapped(descriptor:HostIpcDescriptor,channel:UnixStream,mapping:super::RetainedHostMapping)->Result<Self> {
        if descriptor.read_only {return Err(DataFlowError::Invalid("reader cannot become Host writer".into()));}
        Self::open_mapped_inner(descriptor,channel,mapping)
    }
    /// # Safety
    /// Each `Some(RetainedHostMapping)` is retained by its original MM pool
    /// registration owner. Any `None` entry falls back to grant-local mapping.
    pub unsafe fn open_mapped_views(descriptor:HostIpcDescriptor,channel:UnixStream,mappings:Vec<Option<super::RetainedHostMapping>>)->Result<Self> {
        if descriptor.read_only {return Err(DataFlowError::Invalid("reader cannot become Host writer".into()));}
        Self::open_mapped_views_inner(descriptor,channel,mappings)
    }
    unsafe fn open_mapped_views_inner(descriptor:HostIpcDescriptor,channel:UnixStream,mappings:Vec<Option<super::RetainedHostMapping>>)->Result<Self> {
        if descriptor.fence_protocol!=0 || descriptor.views.is_empty() || descriptor.views.len()>1024 || mappings.len()!=descriptor.views.len() {
            return Err(DataFlowError::Invalid("retained Host mapping views geometry".into()));
        }
        let mut result=Self {mappings:Vec::new(),retained:Vec::new(),views:Vec::with_capacity(descriptor.views.len()),channel,closed:false,closing:false};
        let mut pools=HashMap::<(u64,u64),(usize,usize)>::new();
        let opened=(|| -> Result<()> {
            for (view, retained_opt) in descriptor.views.into_iter().zip(mappings) {
                if view.bytes==0 || view.offset.checked_add(view.bytes).is_none_or(|end|end>view.pool_bytes) {
                    return Err(DataFlowError::Invalid("Host IPC view range".into()));
                }
                let metadata=view.file.metadata()?;
                if metadata.len()!=view.pool_bytes as u64 {
                    return Err(DataFlowError::Invalid("Host pool mapping size".into()));
                }
                if let Some(mapping)=retained_opt {
                    let seals=libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(&view.file),libc::F_GET_SEALS);
                    if mapping.address!=0 && mapping.bytes!=0 && mapping.address.checked_add(mapping.bytes).is_some()
                        && metadata.dev()==mapping.device && metadata.ino()==mapping.inode
                        && view.pool_bytes==mapping.bytes
                        && seals>=0 && seals&(libc::F_SEAL_GROW|libc::F_SEAL_SHRINK)==(libc::F_SEAL_GROW|libc::F_SEAL_SHRINK) {
                        result.views.push(HostView {address:mapping.address+view.offset,bytes:view.bytes});
                        result.retained.push(mapping.owner);
                        continue;
                    }
                }
                let identity=(metadata.dev(),metadata.ino());
                let index=if let Some(&(index,bytes))=pools.get(&identity) {
                    if bytes!=view.pool_bytes {return Err(DataFlowError::Invalid("Host pool mapping size".into()));}
                    index
                } else {
                    let mapping=super::ImportedHostPool::open(view.file,view.pool_bytes)?;
                    let index=result.mappings.len();result.mappings.push(mapping);
                    pools.insert(identity,(index,view.pool_bytes));index
                };
                result.views.push(HostView {address:result.mappings[index].address()?+view.offset,bytes:view.bytes});
            }
            Ok(())
        })();
        if let Err(error)=opened {
            for mapping in &mut result.mappings {let _=mapping.close();}
            return Err(error);
        }
        Ok(result)
    }
    unsafe fn open_mapped_inner(descriptor:HostIpcDescriptor,channel:UnixStream,mapping:super::RetainedHostMapping)->Result<Self> {
        if descriptor.fence_protocol!=0 || descriptor.views.is_empty() || descriptor.views.len()>1024
            || mapping.address==0 || mapping.bytes==0 || mapping.address.checked_add(mapping.bytes).is_none() {
            return Err(DataFlowError::Invalid("retained Host mapping geometry".into()));
        }
        let mut views=Vec::with_capacity(descriptor.views.len());
        for view in descriptor.views {
            let metadata=view.file.metadata()?;
            let seals=libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(&view.file),libc::F_GET_SEALS);
            if metadata.dev()!=mapping.device || metadata.ino()!=mapping.inode || metadata.len()!=mapping.bytes as u64
                || view.pool_bytes!=mapping.bytes || view.bytes==0 || view.offset.checked_add(view.bytes).is_none_or(|end|end>mapping.bytes)
                || seals<0 || seals&(libc::F_SEAL_GROW|libc::F_SEAL_SHRINK)!=(libc::F_SEAL_GROW|libc::F_SEAL_SHRINK) {
                return Err(DataFlowError::Invalid("Host grant and retained sealed mapping identity/geometry mismatch".into()));
            }
            views.push(HostView {address:mapping.address+view.offset,bytes:view.bytes});
        }
        Ok(Self {mappings:vec![],retained:vec![mapping.owner],views,channel,closed:false,closing:false})
    }
    /// # Safety
    /// Descriptor and private channel belong to the same live trusted grant.
    pub unsafe fn open(descriptor:HostIpcDescriptor,channel:UnixStream)->Result<Self> {
        if descriptor.read_only {return Err(DataFlowError::Invalid("reader cannot become Host writer".into()));}
        Self::open_inner(descriptor,channel)
    }
    unsafe fn open_inner(descriptor:HostIpcDescriptor,channel:UnixStream)->Result<Self> {
        if descriptor.fence_protocol>1 || (descriptor.fence_protocol==1 && (!descriptor.views.is_empty() || descriptor.read_only)) || (descriptor.fence_protocol==0 && descriptor.views.is_empty()) || descriptor.views.len()>1024 {return Err(DataFlowError::Invalid("Host IPC view count".into()));}
        for view in &descriptor.views {
            if view.bytes==0 || view.offset.checked_add(view.bytes).is_none_or(|n|n>view.pool_bytes) {
                return Err(DataFlowError::Invalid("Host IPC view range".into()));
            }
        }
        let mut result=Self {mappings:Vec::new(),retained:vec![],views:Vec::new(),channel,closed:false,closing:false};
        // A grant may contain many disjoint slots from one sealed pool. Map
        // the backing file once, while retaining each original authorized view.
        // Identity is kernel file identity, never a caller-supplied pool name.
        // This table is grant-local: close still unmaps before sending its fence.
        let mut pools=HashMap::<(u64,u64),(usize,usize)>::new();
        let opened=(|| -> Result<()> {
            for view in descriptor.views {
                let metadata=view.file.metadata()?;
                if metadata.len()!=view.pool_bytes as u64 {
                    return Err(DataFlowError::Invalid("Host pool mapping size".into()));
                }
                let identity=(metadata.dev(),metadata.ino());
                let index=if let Some(&(index,bytes))=pools.get(&identity) {
                    if bytes!=view.pool_bytes {return Err(DataFlowError::Invalid("Host pool mapping size".into()));}
                    index
                } else {
                    let mapping=super::ImportedHostPool::open(view.file,view.pool_bytes)?;
                    let index=result.mappings.len();result.mappings.push(mapping);
                    pools.insert(identity,(index,view.pool_bytes));index
                };
                result.views.push(HostView {address:result.mappings[index].address()?+view.offset,bytes:view.bytes});
            }
            Ok(())
        })();
        if let Err(error)=opened {
            // No view escaped open_inner, so every mapping can be reclaimed.
            // Failure does not acknowledge physical completion to the exporter.
            for mapping in &mut result.mappings {let _=mapping.close();}
            return Err(error);
        }
        Ok(result)
    }
    /// # Safety
    /// Retain this imported grant through every CPU user and every native batch
    /// copy. Device access requires copy_to_host_batch and its physical join;
    /// a bare pointer, submission result or cancellation is not a fence.
    pub unsafe fn views(&self)->Result<&[HostView]> {
        if self.closing {return Err(DataFlowError::Stale("Host grant closing or closed".into()));}Ok(&self.views)
    }
    /// # Safety
    /// All CPU users/derived tensors are dead. Every native batch device user
    /// has physically joined (all original ExternalTensorRead owners report
    /// physical_joined); unknown/error fences require retaining this grant.
    pub unsafe fn close(&mut self)->Result<()> {
        omni_native_runtime::task::block_on(self.close_async())
    }
    /// # Safety
    /// Same physical-join contract as close. Invalidate views before unmapping, even
    /// if a later unmap or socket write fails. Only the explicit D byte is a fence.
    pub async unsafe fn close_async(&mut self)->Result<()> {
        if self.closed {return Ok(());}
        self.closing=true;
        for mapping in &mut self.mappings {mapping.close()?;}
        self.views.clear();self.retained.clear();
        omni_native_runtime::io::unix::write_owned(self.channel.try_clone()?,vec![b'D'],
            std::time::Duration::from_secs(30)).await?;
        self.closed=true;Ok(())
    }
}
impl Drop for ImportedHostWrite {
    fn drop(&mut self) {
        // An observer disappearing is not a physical fence. Retain the
        // registration owner too, so pool retirement cannot fabricate D.
        if !self.closed {std::mem::forget(std::mem::take(&mut self.retained));}
    }
}
pub struct ImportedHostRead {inner:ImportedHostWrite}
impl ImportedHostRead {
    /// # Safety
    /// Same retained-registration/slot-capability/fence contract as write.
    pub unsafe fn open_mapped(descriptor:HostIpcDescriptor,channel:UnixStream,mapping:super::RetainedHostMapping)->Result<Self> {
        if !descriptor.read_only {return Err(DataFlowError::Invalid("writer is not Host reader".into()));}
        Ok(Self {inner:ImportedHostWrite::open_mapped_inner(descriptor,channel,mapping)?})
    }
    /// # Safety
    /// Same retained-registration/slot-capability/fence contract as write.
    pub unsafe fn open_mapped_views(descriptor:HostIpcDescriptor,channel:UnixStream,mappings:Vec<Option<super::RetainedHostMapping>>)->Result<Self> {
        if !descriptor.read_only {return Err(DataFlowError::Invalid("writer is not Host reader".into()));}
        Ok(Self {inner:ImportedHostWrite::open_mapped_views_inner(descriptor,channel,mappings)?})
    }
    /// # Safety
    /// Trusted reader grant/channel; all accesses must remain read-only CPU.
    pub unsafe fn open(descriptor:HostIpcDescriptor,channel:UnixStream)->Result<Self> {
        if !descriptor.read_only {return Err(DataFlowError::Invalid("writer is not Host reader".into()));}
        Ok(Self {inner:ImportedHostWrite::open_inner(descriptor,channel)?})
    }
    /// # Safety
    /// Only read through views, and never retain them after close/drop.
    pub unsafe fn views(&self)->Result<&[HostView]> {self.inner.views()}
    /// # Safety
    /// All users and derived tensors have stopped; any native batch device use
    /// follows the same physical-join contract as ImportedHostWrite::close.
    pub unsafe fn close(&mut self)->Result<()> {self.inner.close()}
    /// # Safety
    /// Same physical-join contract as close.
    pub async unsafe fn close_async(&mut self)->Result<()> {self.inner.close_async().await}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{MemoryPools,Location,StorageMedium};
    fn fixture()->(MemoryPools,Vec<crate::memory::Allocation>) {
        let pools=MemoryPools::default();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),3,8).unwrap();
        let allocations=pools.allocate_batch(&location,8,3).unwrap();(pools,allocations)
    }
    #[test]
    fn ipc_host_writer_and_reader_keep_real_pins_until_close_even_after_cancel() {
        let (pools,a)=fixture();let mut write=pools.prepare_host_write(&a[..2]).unwrap();
        let (server,client)=UnixStream::pair().unwrap();let descriptor=write.export_ipc(server).unwrap();
        let mut imported=unsafe {ImportedHostWrite::open(descriptor,client).unwrap()};
        assert_eq!(imported.mappings.len(),1);
        unsafe {for (i,v) in imported.views().unwrap().iter().enumerate() {std::ptr::write_bytes(v.address as *mut u8,17+i as u8,v.bytes);}}
        assert!(pools.free_batch(&a[..2]).is_err());assert!(pools.read(&a[0]).is_err());
        write.cancel();assert_eq!(write.poll(),Poll::Pending);
        assert!(matches!(pools.write(&a[2],&[99;8]),Completion::Complete));
        unsafe {imported.close().unwrap();}assert_eq!(crate::memory::await_poll(||write.poll()),ProducerOutcome::Cancelled);
        assert_eq!(pools.read(&a[0]).unwrap(),vec![17;8]);
        let mut read=pools.prepare_host_read(&a[..2]).unwrap();let (server,client)=UnixStream::pair().unwrap();
        let mut imported=unsafe {ImportedHostRead::open(read.export_ipc(server).unwrap(),client).unwrap()};
        assert_eq!(imported.inner.mappings.len(),1);
        unsafe {assert_eq!(*(imported.views().unwrap()[1].address as *const u8),18);}
        assert!(pools.free_batch(&a[..2]).is_err());
        unsafe {imported.close().unwrap();}assert_eq!(read.poll(),Poll::Ready(ProducerOutcome::Complete));
        pools.free_batch(&a).unwrap();
    }
    #[test]
    fn host_mapping_reuse_preserves_distinct_files_and_repeated_views() {
        let (pools,a)=fixture();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"other".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),1,8).unwrap();
        let b=pools.allocate_batch(&location,8,1).unwrap();
        let selected=vec![a[0].clone(),b[0].clone()];
        let mut write=pools.prepare_host_write(&selected).unwrap();
        let (server,client)=UnixStream::pair().unwrap();
        let mut descriptor=write.export_ipc(server).unwrap();
        let v=&descriptor.views[0];
        descriptor.views.push(HostIpcView {file:v.file.try_clone().unwrap(),offset:v.offset,bytes:v.bytes,pool_bytes:v.pool_bytes,pool:v.pool.clone()});
        let mut imported=unsafe {ImportedHostWrite::open(descriptor,client).unwrap()};
        assert_eq!(imported.mappings.len(),2);
        unsafe {
            let views=imported.views().unwrap();
            assert_eq!(views[0].address,views[2].address);
            assert_ne!(views[0].address,views[1].address);
            std::ptr::write_bytes(views[0].address as *mut u8,31,views[0].bytes);
            std::ptr::write_bytes(views[1].address as *mut u8,47,views[1].bytes);
            assert!(pools.free_batch(&a[..1]).is_err());
            assert!(pools.free_batch(&b).is_err());
            imported.close().unwrap();
        }
        assert_eq!(crate::memory::await_poll(||write.poll()),ProducerOutcome::Complete);
        assert_eq!(pools.read(&a[0]).unwrap(),vec![31;8]);
        assert_eq!(pools.read(&b[0]).unwrap(),vec![47;8]);
        pools.free_batch(&a).unwrap();
        pools.free_batch(&b).unwrap();
    }
    #[test]
    fn duplicate_file_with_invalid_geometry_never_acknowledges() {
        let (pools,a)=fixture();let mut write=pools.prepare_host_write(&a[..2]).unwrap();
        let (server,client)=UnixStream::pair().unwrap();
        let mut descriptor=write.export_ipc(server).unwrap();
        descriptor.views[1].pool_bytes+=8;
        assert!(unsafe {ImportedHostWrite::open(descriptor,client)}.is_err());
        assert!(matches!(crate::memory::await_poll(||write.poll()),ProducerOutcome::Unknown(_)));
        assert!(pools.free_batch(&a[..2]).is_err());
    }
    struct RetainedFixture {pool:std::sync::Mutex<super::super::ImportedHostPool>,address:usize,bytes:usize,device:u64,inode:u64}
    impl RetainedFixture {
        unsafe fn open(view:&HostIpcView)->std::sync::Arc<Self> {
            let pool=super::super::ImportedHostPool::open(view.file.try_clone().unwrap(),view.pool_bytes).unwrap();
            let address=pool.address().unwrap();let (device,inode)=pool.identity().unwrap();
            std::sync::Arc::new(Self {pool:std::sync::Mutex::new(pool),address,bytes:view.pool_bytes,device,inode})
        }
        fn borrow(self:&std::sync::Arc<Self>)->super::super::RetainedHostMapping {
            super::super::RetainedHostMapping {address:self.address,bytes:self.bytes,device:self.device,inode:self.inode,owner:self.clone()}
        }
    }
    #[test]
    fn retained_mapping_keeps_each_original_slot_grant_and_normal_close() {
        let (pools,a)=fixture();let mut first=pools.prepare_host_write(&a[..1]).unwrap();let mut second=pools.prepare_host_write(&a[1..2]).unwrap();
        let (server,client)=UnixStream::pair().unwrap();let descriptor=first.export_ipc(server).unwrap();
        let owner=unsafe {RetainedFixture::open(&descriptor.views[0])};
        let mut one=unsafe {ImportedHostWrite::open_mapped(descriptor,client,owner.borrow()).unwrap()};
        let (server,client)=UnixStream::pair().unwrap();let descriptor=second.export_ipc(server).unwrap();let expected=owner.address+descriptor.views[0].offset;
        let mut two=unsafe {ImportedHostWrite::open_mapped(descriptor,client,owner.borrow()).unwrap()};
        assert!(one.mappings.is_empty() && two.mappings.is_empty());assert_eq!(std::sync::Arc::strong_count(&owner),3);
        unsafe {assert_eq!(two.views().unwrap()[0].address,expected);std::ptr::write_bytes(one.views().unwrap()[0].address as *mut u8,31,8);std::ptr::write_bytes(two.views().unwrap()[0].address as *mut u8,47,8);one.close().unwrap();}
        assert_eq!(crate::memory::await_poll(||first.poll()),ProducerOutcome::Complete);assert_eq!(std::sync::Arc::strong_count(&owner),2);
        assert!(pools.free_batch(&a[1..2]).is_err());assert_eq!(second.poll(),Poll::Pending);
        unsafe {two.close().unwrap();}assert_eq!(crate::memory::await_poll(||second.poll()),ProducerOutcome::Complete);
        assert_eq!(std::sync::Arc::strong_count(&owner),1);assert_eq!(pools.read(&a[0]).unwrap(),vec![31;8]);assert_eq!(pools.read(&a[1]).unwrap(),vec![47;8]);
        unsafe {owner.pool.lock().unwrap().close().unwrap();}pools.free_batch(&a).unwrap();
    }
    #[test]
    fn retained_mapping_rejects_wrong_identity_geometry_and_unsealed_fd_without_ack() {
        for mode in 0..3 {
            let (pools,a)=fixture();let mut write=pools.prepare_host_write(&a[..1]).unwrap();let (server,client)=UnixStream::pair().unwrap();let mut descriptor=write.export_ipc(server).unwrap();
            let owner=unsafe {RetainedFixture::open(&descriptor.views[0])};let mut mapping=owner.borrow();
            match mode {
                0=>mapping.inode=mapping.inode.wrapping_add(1),
                1=>descriptor.views[0].pool_bytes+=1,
                _=>{let file=tempfile::tempfile().unwrap();file.set_len(mapping.bytes as u64).unwrap();let metadata=file.metadata().unwrap();mapping.device=metadata.dev();mapping.inode=metadata.ino();descriptor.views[0].file=file;},
            }
            assert!(unsafe {ImportedHostWrite::open_mapped(descriptor,client,mapping)}.is_err());
            assert_eq!(std::sync::Arc::strong_count(&owner),1);assert!(matches!(crate::memory::await_poll(||write.poll()),ProducerOutcome::Unknown(_)));assert!(pools.free_batch(&a[..1]).is_err());
            unsafe {owner.pool.lock().unwrap().close().unwrap();}
        }
    }
    #[test]
    fn joined_retained_mapping_d_failure_invalidates_views_but_never_releases_original_slot() {
        let (pools,a)=fixture();let mut write=pools.prepare_host_write(&a[..1]).unwrap();
        let (server,client)=UnixStream::pair().unwrap();
        // Fault transport only. No CPU or GPU user exists beyond this scope;
        // the peer cannot consume D, so this never proves original completion.
        server.shutdown(std::net::Shutdown::Read).unwrap();
        let descriptor=write.export_ipc(server).unwrap();let owner=unsafe {RetainedFixture::open(&descriptor.views[0])};
        let mut imported=unsafe {ImportedHostWrite::open_mapped(descriptor,client,owner.borrow()).unwrap()};
        unsafe {let view=imported.views().unwrap()[0];std::ptr::write_bytes(view.address as *mut u8,91,view.bytes);}
        assert_eq!(std::sync::Arc::strong_count(&owner),2);
        assert!(unsafe {imported.close()}.is_err());
        assert!(unsafe {imported.views()}.is_err());assert_eq!(std::sync::Arc::strong_count(&owner),1);
        assert!(matches!(crate::memory::await_poll(||write.poll()),ProducerOutcome::Unknown(_)));
        assert!(pools.free_batch(&a[..1]).is_err(),"local mapping borrow release cannot retire the original slot fence");
        unsafe {owner.pool.lock().unwrap().close().unwrap();}
        // Quarantine remains original: do not fabricate D or free the slot.
    }
    #[test]
    fn retained_mapping_unknown_grant_drop_keeps_registration_and_real_pins() {
        let (pools,a)=fixture();let mut write=pools.prepare_host_write(&a[..1]).unwrap();let (server,client)=UnixStream::pair().unwrap();let descriptor=write.export_ipc(server).unwrap();
        let owner=unsafe {RetainedFixture::open(&descriptor.views[0])};let weak=std::sync::Arc::downgrade(&owner);
        let imported=unsafe {ImportedHostWrite::open_mapped(descriptor,client,owner.borrow()).unwrap()};drop(owner);drop(imported);
        assert!(weak.upgrade().is_some(),"unknown completion must retain the original mapping owner");
        assert!(matches!(crate::memory::await_poll(||write.poll()),ProducerOutcome::Unknown(_)));assert!(pools.free_batch(&a[..1]).is_err());
        // Deliberate quarantine: no later invented D, unmap or slot free.
    }
    #[test]
    #[ignore = "local ABBA mapping benchmark; run explicitly without model load"]
    fn benchmark_grant_mapping_reuse() {
        let pools=MemoryPools::default();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"mapping-bench".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),256,4096).unwrap();
        let allocations=pools.allocate_batch(&location,4096,256).unwrap();
        for round in 0..3 {
            for candidate in [false,true,true,false] {
                let mut elapsed=Vec::new();
                for _ in 0..16 {
                    let mut write=pools.prepare_host_write(&allocations).unwrap();
                    let (server,client)=UnixStream::pair().unwrap();
                    let descriptor=write.export_ipc(server).unwrap();
                    let start=std::time::Instant::now();
                    let mut imported=unsafe {if candidate {ImportedHostWrite::open(descriptor,client).unwrap()} else {
                        let mut result=ImportedHostWrite {mappings:Vec::new(),retained:vec![],views:Vec::new(),channel:client,closed:false,closing:false};
                        for view in descriptor.views {
                            let mapping=super::super::ImportedHostPool::open(view.file,view.pool_bytes).unwrap();
                            result.views.push(HostView {address:mapping.address().unwrap()+view.offset,bytes:view.bytes});
                            result.mappings.push(mapping);
                        }
                        result
                    }};
                    unsafe {for v in imported.views().unwrap() {std::ptr::write_bytes(v.address as *mut u8,13,v.bytes);}imported.close().unwrap();}
                    elapsed.push(start.elapsed().as_secs_f64()*1000.0);
                    assert_eq!(crate::memory::await_poll(||write.poll()),ProducerOutcome::Complete);
                }
                eprintln!("mapping ABBA round={round} candidate={candidate} mean_ms={:.6}",elapsed.iter().sum::<f64>()/elapsed.len() as f64);
            }
        }
        pools.free_batch(&allocations).unwrap();
    }
    #[test]
    fn failed_close_never_reexports_unmapped_views() {
        let (pools,a)=fixture();let mut write=pools.prepare_host_write(&a[..1]).unwrap();
        let (server,client)=UnixStream::pair().unwrap();
        let descriptor=write.export_ipc(server).unwrap();
        let mut imported=unsafe {ImportedHostWrite::open(descriptor,client).unwrap()};
        unsafe {assert_eq!(imported.views().unwrap().len(),1);}
        // Lose the channel before the local completion write. No D was sent,
        // and the unmap must still make all subsequent view exports invalid.
        drop(write);
        unsafe {
            assert!(imported.close().is_err());
            assert!(matches!(imported.views(),Err(DataFlowError::Stale(_))));
        }
        assert!(pools.free_batch(&a[..1]).is_err());
    }
    #[test]
    fn host_eof_quarantines_only_accessed_slots_and_safe_local_finish_releases() {
        let (pools,a)=fixture();let mut read=pools.prepare_host_read(&a[..1]).unwrap();
        let (server,client)=UnixStream::pair().unwrap();drop(read.export_ipc(server).unwrap());drop(client);
        assert!(matches!(read.poll(),Poll::Ready(ProducerOutcome::Unknown(_))));
        assert!(pools.free_batch(&a[..1]).is_err());
        // A lost read-only peer cannot mutate immutable data. Its retained read
        // pin forbids reuse/write, while independent readers remain safe.
        assert_eq!(pools.read(&a[0]).unwrap(),vec![0;8]);
        assert!(pools.prepare_host_write(&a[..1]).is_err());
        let mut write=pools.prepare_host_write(&a[1..]).unwrap();
        unsafe {for v in write.views().unwrap() {std::ptr::write_bytes(v.address as *mut u8,23,v.bytes);}write.finish().unwrap();}
        assert_eq!(write.poll(),Poll::Ready(ProducerOutcome::Complete));pools.free_batch(&a[1..]).unwrap();
    }
    #[test]
    fn batch_write_validates_every_member_before_modifying_any_target() {
        let (pools,a)=fixture();
        assert!(matches!(pools.write_batch(&[(a[0].clone(),vec![1;8]),(a[1].clone(),vec![2;7])]),Completion::FailedSafe(_)));
        assert_eq!(pools.read(&a[0]).unwrap(),vec![0;8]);
        assert!(matches!(pools.write_batch(&[(a[0].clone(),vec![1;8]),(a[0].clone(),vec![2;8])]),Completion::FailedSafe(_)));
        assert_eq!(pools.read(&a[0]).unwrap(),vec![0;8]);
        assert!(matches!(pools.write_batch(&[(a[0].clone(),vec![1;8]),(a[1].clone(),vec![2;8])]),Completion::Complete));
        assert_eq!(pools.read(&a[1]).unwrap(),vec![2;8]);pools.free_batch(&a).unwrap();
    }
    #[test]
    fn variable_buffers_share_arena_and_copy_exact_bytes_across_backing_units() {
        let pools=MemoryPools::default();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"variable".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),32,16).unwrap();
        let a=pools.allocate_buffers(&location,&[(33,64),(7,16),(33,64)]).unwrap();
        assert_eq!(a.iter().map(|a|a.bytes).collect::<Vec<_>>(),vec![33,7,33]);
        assert_eq!(a[0].reserved_slots(),3);
        assert!(matches!(pools.write_batch(&[(a[0].clone(),vec![17;33]),(a[1].clone(),vec![21;7])]),Completion::Complete));
        assert!(matches!(pools.copy_batch(&[(a[0].clone(),a[2].clone())]),Completion::Complete));
        assert_eq!(pools.read(&a[2]).unwrap(),vec![17;33]);assert_eq!(pools.read(&a[1]).unwrap(),vec![21;7]);
        let dir=tempfile::tempdir().unwrap();let file=Location {pool:"variable-file".into(),storage:StorageMedium::File {volume:"v".into()},..location.clone()};
        pools.register_temporary_file(file.clone(),dir.path(),8,8,crate::memory::FileDurability::SyncData).unwrap();
        let f=pools.allocate_buffers(&file,&[(33,16)]).unwrap();
        assert!(matches!(pools.copy_batch(&[(a[0].clone(),f[0].clone())]),Completion::Complete));assert_eq!(pools.read(&f[0]).unwrap(),vec![17;33]);
        let mut writer=pools.prepare_host_write(&a[..1]).unwrap();writer.retain_completed_pins();
        let (server,client)=UnixStream::pair().unwrap();let mut imported=unsafe {ImportedHostWrite::open(writer.export_ipc(server).unwrap(),client).unwrap()};
        unsafe {let v=imported.views().unwrap()[0];assert_eq!(v.bytes,33);assert_eq!(v.address%64,0);std::ptr::write_bytes(v.address as *mut u8,29,33);imported.close().unwrap();}
        assert_eq!(writer.poll(),Poll::Ready(ProducerOutcome::Complete));assert!(pools.free_batch(&a).is_err());assert!(pools.read(&a[0]).is_err());
        writer.release_completed_pins();assert_eq!(pools.read(&a[0]).unwrap(),vec![29;33]);
        pools.free_group(&[a.clone(),f].concat()).unwrap();assert_eq!(pools.usage(&location).unwrap().available,32);
    }
    #[test]
    fn joined_host_participants_retain_one_exclusive_pin_until_every_peer_closes() {
        let (pools,a)=fixture();let mut first=pools.prepare_host_write(&a[..1]).unwrap();
        let mut second=first.joined_participant().unwrap();
        let (server,client)=UnixStream::pair().unwrap();
        let mut one=unsafe {ImportedHostWrite::open(first.export_ipc(server).unwrap(),client).unwrap()};
        assert!(first.joined_participant().is_err());
        let (server,client)=UnixStream::pair().unwrap();
        let mut two=unsafe {ImportedHostWrite::open(second.export_ipc(server).unwrap(),client).unwrap()};
        unsafe {let v=one.views().unwrap()[0];std::ptr::write_bytes(v.address as *mut u8,17,v.bytes);}
        unsafe {assert_eq!(*(two.views().unwrap()[0].address as *const u8),17);one.close().unwrap();}
        assert_eq!(first.poll(),Poll::Ready(ProducerOutcome::Complete));
        assert!(pools.free_batch(&a[..1]).is_err());assert!(pools.prepare_host_write(&a[..1]).is_err());
        second.cancel();assert_eq!(second.poll(),Poll::Pending);
        unsafe {two.close().unwrap();}assert_eq!(crate::memory::await_poll(||second.poll()),ProducerOutcome::Cancelled);
        assert_eq!(pools.read(&a[0]).unwrap(),vec![17;8]);pools.free_batch(&a).unwrap();
    }
    #[test]
    fn joined_host_unknown_peer_quarantines_the_original_allocation() {
        let (pools,a)=fixture();let mut first=pools.prepare_host_write(&a[..1]).unwrap();
        let mut second=first.joined_participant().unwrap();
        let (server,client)=UnixStream::pair().unwrap();first.export_ipc(server).unwrap();drop(client);
        assert!(matches!(first.poll(),Poll::Ready(ProducerOutcome::Unknown(_))));
        second.cancel();assert_eq!(crate::memory::await_poll(||second.poll()),ProducerOutcome::Cancelled);
        assert!(matches!(pools.free_batch(&a[..1]),Err(DataFlowError::Quarantined(_))));
        pools.free_batch(&a[1..]).unwrap();
    }

}
