//! Long-lived tensor backing mappings. Each actual access still requires a
//! request-owned read/write grant; mapping a pool does not allocate its slots.
use crate::{memory::{ImportedHostPool, ImportedDevicePool, DevicePoolDescriptor},
    service::protocol::{PoolAttach, producer_socket}, types::{DataFlowError, Result}};
use serde::Deserialize;
use std::{fs::File, io, net::Shutdown, os::unix::net::UnixStream, path::Path, time::Duration};

enum Mapping {Host(ImportedHostPool), Device(ImportedDevicePool)}
#[derive(Deserialize)]
#[serde(tag="medium", rename_all="snake_case", deny_unknown_fields)]
enum Descriptor {Host {bytes:usize,page_bytes:usize}, Device {descriptor:DevicePoolDescriptor}}
#[derive(Deserialize)]
#[serde(tag="status", rename_all="snake_case", deny_unknown_fields)]
enum Reply {Ok {data:Descriptor}, Error {kind:String,message:String}}

pub struct NativePool {
    mapping: Option<Mapping>, channel: UnixStream, bytes: usize, page_bytes: usize,pid:u32,
    device: Option<u32>, exposed: bool, closed: bool,
}
impl NativePool {
    /// # Safety
    /// Trusted MM/rank only. A pool mapping is not a slot access capability;
    /// callers retain every corresponding request grant and actual IO fence.
    pub unsafe fn attach(socket:&Path, request:&PoolAttach, ordinal:u32, timeout:Duration)->Result<Self> {
        omni_native_runtime::task::block_on(Self::attach_async(socket,request,ordinal,timeout))
    }
    /// # Safety
    /// Same mapping/grant/fence contract as attach; only descriptor IO yields.
    pub async unsafe fn attach_async(socket:&Path,request:&PoolAttach,ordinal:u32,timeout:Duration)->Result<Self> {
        if request.pool.is_empty() {return Err(DataFlowError::Invalid("pool mapping requires registered pool identity".into()));}
        if timeout.is_zero() || timeout>Duration::from_secs(60) {return Err(DataFlowError::Invalid("pool handshake timeout".into()));}
        #[derive(serde::Serialize)]
        struct Wire<'a> {
            #[serde(flatten)]
            inner: &'a PoolAttach,
            #[serde(skip_serializing_if = "Option::is_none")]
            peer_tgid: Option<i32>,
        }
        let wire = Wire { inner: request, peer_tgid: crate::memory::current_ipc_peer_id() };
        let mut frame=serde_json::to_vec(&wire)?;frame.push(b'\n');
        let mut response=Vec::new();let mut descriptors=Vec::new();let mut chunk=[0;8192];
        let (channel,received)=omni_native_runtime::io::unix::handshake(
            producer_socket(socket),frame,timeout,move |fd| {
                let (n,mut fds)=match super::ancillary::receive(&fd,&mut chunk) {
                    Ok(value)=>value,
                    Err(DataFlowError::Io(error))=>return Err(error),
                    Err(error)=>return Ok(Some(Err(error))),
                };
                descriptors.append(&mut fds);
                if n==0 {return Err(io::Error::new(io::ErrorKind::UnexpectedEof,"native pool handshake unavailable"));}
                response.extend_from_slice(&chunk[..n]);
                if descriptors.len()>1 || response.len()>256*1024 {return Ok(Some(Err(DataFlowError::Invalid("native pool descriptor bound".into()))));}
                if let Some(end)=response.iter().position(|b|*b==b'\n') {
                    if end+1!=response.len() {return Ok(Some(Err(DataFlowError::Invalid("extra pool handshake bytes".into()))));}
                    return Ok(Some(Ok((std::mem::take(&mut response),std::mem::take(&mut descriptors)))));
                }
                Ok(None)
            }).await?;
        let (response,mut descriptors)=received?;
        let result=(|| {
            let descriptor=match serde_json::from_slice::<Reply>(&response)? {
                Reply::Ok {data}=>data,
                Reply::Error {kind,message}=>return Err(DataFlowError::from_wire(&kind,message)),
            };
            channel.set_read_timeout(None)?;channel.set_write_timeout(None)?;
            let (mapping,bytes,page_bytes,device)=match descriptor {
                Descriptor::Host {bytes,page_bytes}=> {
                    if descriptors.len()!=1 || bytes==0 || page_bytes==0 || bytes%page_bytes!=0 {return Err(DataFlowError::Invalid("Host pool descriptor/FD mismatch".into()));}
                    let file=File::from(descriptors.pop().unwrap());
                    (Mapping::Host(ImportedHostPool::open_retained(file,bytes)?),bytes,page_bytes,None)
                },
                Descriptor::Device {descriptor}=> {
                    if !descriptors.is_empty() {return Err(DataFlowError::Invalid("Device pool cannot include Host FD".into()));}
                    let bytes=descriptor.bytes;let page_bytes=descriptor.page_bytes;
                    (Mapping::Device(ImportedDevicePool::open(descriptor,ordinal)?),bytes,page_bytes,Some(ordinal))
                },
            };
            Ok((mapping,bytes,page_bytes,device))
        })();
        match result {
            Ok((mapping,bytes,page_bytes,device))=> {
                Ok(Self {mapping:Some(mapping),channel,bytes,page_bytes,device,exposed:false,closed:false,pid:std::process::id()})
            },
            Err(error)=> {let _=channel.shutdown(Shutdown::Both);Err(error)},
        }
    }
    pub fn bytes(&self)->usize {self.bytes}
    pub fn page_bytes(&self)->usize {self.page_bytes}
    pub fn device(&self)->Option<u32> {self.device}
    pub fn device_target(&self)->Option<crate::memory::DeviceTarget> {
        match (self.mapping.as_ref(), self.device) {
            (Some(Mapping::Device(pool)), Some(ordinal)) => Some(crate::memory::DeviceTarget {
                kind: pool.device_kind(),
                ordinal,
            }),
            _ => None,
        }
    }
    /// Geometry/identity of this already retained mapping. This authorizes no
    /// slot access; each use still requires its original Host writer grant.
    pub unsafe fn host_mapping(&mut self)->Result<(usize,usize,u64,u64)> {
        self.check_process()?;
        if self.closed {return Err(DataFlowError::Stale("native pool is closed".into()));}
        let Some(Mapping::Host(pool))=self.mapping.as_ref() else {return Err(DataFlowError::Invalid("Host mapping required".into()));};
        let (device,inode)=pool.identity()?;let address=pool.address()?;self.exposed=true;
        Ok((address,self.bytes,device,inode))
    }
    /// # Safety
    /// Only construct checked views. Access requires live slot leases/fences;
    /// no derived tensor or pointer may outlive this object or its close.
    pub unsafe fn address(&mut self)->Result<u64> {
        self.check_process()?;
        if self.closed {return Err(DataFlowError::Stale("native pool is closed".into()));}
        self.exposed=true;
        match self.mapping.as_mut().unwrap() {Mapping::Host(pool)=>Ok(pool.address()? as u64),Mapping::Device(pool)=>Ok(pool.view()?.address)}
    }
    /// Preserve this mapping while the native callback joins its actual
    /// consumer stream. The caller still owns each referenced slot grant.
    pub async fn wait_stream_completion(&mut self,stream:Option<u64>)->Result<()> {
        self.check_process()?;
        if self.closed {return Err(DataFlowError::Stale("native pool is closed".into()));}
        match self.mapping.as_mut().unwrap() {
            Mapping::Host(_)=>if stream.is_some_and(|value|value!=0) {Err(DataFlowError::Invalid("Host mapping cannot fence a CUDA stream".into()))}else{Ok(())},
            Mapping::Device(pool)=>pool.wait_stream_completion(stream.ok_or_else(||DataFlowError::Invalid("model padding close requires actual consumer stream".into()))?).await,
        }
    }
    /// # Safety
    /// All tensors derived from this mapping are dead, every CPU access joined
    /// and every GPU access actually fenced. Cancellation/EOF are not fences.
    pub unsafe fn close(&mut self)->Result<()> {
        omni_native_runtime::task::block_on(self.close_async(false))
    }
    /// # Safety
    /// The same access-fence contract as close; synchronize=true also joins
    /// device users before closing the mapping during final owner shutdown.
    pub async unsafe fn close_async(&mut self,synchronize:bool)->Result<()> {
        self.check_process()?;
        if self.closed {return Ok(());}
        match self.mapping.as_mut().unwrap() {
            Mapping::Host(pool)=>pool.close()?,
            Mapping::Device(pool)=>if synchronize {pool.synchronize_and_close()?}else{pool.close()?},
        }
        omni_native_runtime::io::unix::write_owned(self.channel.try_clone()?,vec![b'D'],Duration::from_secs(30)).await?;
        self.closed=true;Ok(())
    }
    fn check_process(&self)->Result<()> {
        if self.pid!=std::process::id() {return Err(DataFlowError::Stale("pool mapping inherited across fork".into()));}Ok(())
    }
    /// # Safety
    /// All exported tensor objects are dead and no new access can be submitted.
    /// The final device fence is performed here, not trusted from Python.
    pub unsafe fn synchronize_and_close(&mut self)->Result<()> {
        omni_native_runtime::task::block_on(self.close_async(true))
    }

}
impl Drop for NativePool {
    fn drop(&mut self) {
        if self.pid!=std::process::id() {if let Some(mapping)=self.mapping.take(){std::mem::forget(mapping);}return;}
        if !self.exposed && !self.closed {
            // Never park a runtime worker in Drop. An unexposed mapping has no
            // tensor users; only a completed local close permits a D frame.
            let closed=unsafe {match self.mapping.as_mut().unwrap() {
                Mapping::Host(pool)=>pool.close(),Mapping::Device(pool)=>pool.close(),
            }}.is_ok();
            if closed {
                use std::os::fd::AsRawFd;
                let sent=unsafe {libc::send(self.channel.as_raw_fd(),b"D".as_ptr().cast(),1,libc::MSG_DONTWAIT|libc::MSG_NOSIGNAL)};
                self.closed=sent==1;
            }
        }
        // Unknown exposed mappings retain backing, never invent close ACK.
        let _=self.channel.shutdown(Shutdown::Both);
    }
}
