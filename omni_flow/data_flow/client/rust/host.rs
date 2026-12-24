//! SCM_RIGHTS tensor grants: metadata carries FD indices, never FD numbers or
//! process addresses. Slot ownership stays in the MM's original native job.
use crate::{memory::{HostIpcDescriptor,HostIpcView,ImportedHostRead,ImportedHostWrite},service::protocol::{HostAttach,producer_socket},types::{DataFlowError,Result}};
use serde::Deserialize;
use std::{io,fs::File,os::{fd::OwnedFd,unix::net::UnixStream},path::Path,time::Duration};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct View {fd_index:usize,offset:usize,bytes:usize,pool_bytes:usize,#[serde(default)] pool:Option<String>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {#[serde(default)] fence_protocol:u32,read_only:bool,views:Vec<View>}
#[derive(Deserialize)]
#[serde(tag="status",rename_all="snake_case",deny_unknown_fields)]
enum Reply {Ok {data:Descriptor},Error {kind:String,message:String}}
pub enum HostGrant {Read(ImportedHostRead),Write(ImportedHostWrite)}
impl HostGrant {
    pub fn read_only(&self)->bool {matches!(self,Self::Read(_))}
    /// # Safety
    /// Respect read_only and retain the original grant. Native batch GPU access
    /// must use copy_to_host_batch and join its captured physical fence.
    pub unsafe fn views(&self)->Result<&[crate::memory::HostView]> {match self {Self::Read(r)=>r.views(),Self::Write(w)=>w.views()}}
    /// # Safety
    /// All derived tensors and CPU users must be dead/joined. Every native batch
    /// device user must report physical_joined before this original grant closes.
    /// Unknown completion retains the grant; arbitrary CUDA/RDMA is not allowed.
    pub unsafe fn close(&mut self)->Result<()> {match self {Self::Read(r)=>r.close(),Self::Write(w)=>w.close()}}
    /// # Safety
    /// Same physical-join contract as close; D acknowledges an established join.
    pub async unsafe fn close_async(&mut self)->Result<()> {match self {Self::Read(r)=>r.close_async().await,Self::Write(w)=>w.close_async().await}}
}
/// # Safety
/// Trusted local MM only, with the HostGrant lifetime/read-only contract.
pub unsafe fn attach(socket:&Path,request:&HostAttach,timeout:Duration)->Result<HostGrant> {
    omni_native_runtime::task::block_on(attach_async(socket,request,timeout))
}
/// # Safety
/// Same trusted-MM and physical-join ownership contract as attach. The native owned
/// handshake survives observer drop; descriptor receipt alone is not a fence.
pub async unsafe fn attach_async(socket:&Path,request:&HostAttach,timeout:Duration)->Result<HostGrant> {
    attach_with_mapping_async(socket,request,timeout,None).await
}
/// # Safety
/// The explicit registration mapping owner and the original slot grant are
/// separate capabilities. A rejected identity never falls back to remapping.
pub async unsafe fn attach_with_mapping_async(socket:&Path,request:&HostAttach,timeout:Duration,mapping:Option<crate::memory::RetainedHostMapping>)->Result<HostGrant> {
    attach_inner_async(socket,request,timeout,mapping,None).await
}
/// # Safety
/// Same trusted-MM and physical-join ownership contract as attach. Reuses
/// process-retained Host pool mappings from `registry` whenever view pool
/// identities match, avoiding per-request `mmap`/`munmap` TLB shootdowns.
pub async unsafe fn attach_with_registry_async(
    socket:&Path,
    request:&HostAttach,
    timeout:Duration,
    registry:Option<std::sync::Arc<super::pool_owner::NativePoolRegistry>>,
)->Result<HostGrant> {
    attach_inner_async(socket,request,timeout,None,registry).await
}
async unsafe fn attach_inner_async(
    socket:&Path,
    request:&HostAttach,
    timeout:Duration,
    mapping:Option<crate::memory::RetainedHostMapping>,
    registry:Option<std::sync::Arc<super::pool_owner::NativePoolRegistry>>,
)->Result<HostGrant> {
    if !request.host || timeout.is_zero() || timeout>Duration::from_secs(60) {return Err(DataFlowError::Invalid("Host grant handshake".into()));}
    let mut frame=serde_json::to_vec(request)?;frame.push(b'\n');
    let mut response=Vec::new();let mut fds=Vec::new();let mut chunk=[0;8192];
    let (channel,received)=omni_native_runtime::io::unix::handshake(
        producer_socket(socket),frame,timeout,move |fd| {
            let (n,mut received)=match super::ancillary::receive(&fd,&mut chunk) {
                Ok(value)=>value,
                Err(DataFlowError::Io(error))=>return Err(error),
                Err(error)=>return Ok(Some(Err(error))),
            };
            fds.append(&mut received);
            if n==0 {return Err(io::Error::new(io::ErrorKind::UnexpectedEof,"Host native handshake EOF"));}
            response.extend_from_slice(&chunk[..n]);
            if response.len()>1024*1024 || fds.len()>super::ancillary::MAX_HOST_FDS {return Ok(Some(Err(DataFlowError::Invalid("Host native frame bounds".into()))));}
            if let Some(end)=response.iter().position(|b|*b==b'\n') {
                if end+1!=response.len() {return Ok(Some(Err(DataFlowError::Invalid("extra Host native frame bytes".into()))));}
                return Ok(Some(Ok((std::mem::take(&mut response),std::mem::take(&mut fds)))));
            }
            Ok(None)
        }).await?;
    let (response,fds)=received?;
    if mapping.is_some() || registry.is_none() {
        return open_reply_mapped(&response,fds,channel,mapping);
    }
    open_reply_with_registry(&response,fds,channel,registry.unwrap()).await
}
unsafe fn open_reply(response:&[u8],fds:Vec<OwnedFd>,channel:UnixStream)->Result<HostGrant> {
    open_reply_mapped(response,fds,channel,None)
}
async unsafe fn open_reply_with_registry(
    response:&[u8],
    fds:Vec<OwnedFd>,
    channel:UnixStream,
    registry:std::sync::Arc<super::pool_owner::NativePoolRegistry>,
)->Result<HostGrant> {
    let d=match serde_json::from_slice::<Reply>(response)? {Reply::Ok {data}=>data,Reply::Error {kind,message}=>return Err(DataFlowError::from_wire(&kind,message))};
    if d.fence_protocol>1 || (d.fence_protocol==1 && (!d.views.is_empty() || !fds.is_empty() || d.read_only)) || (d.fence_protocol==0 && (d.views.is_empty() || fds.is_empty())) || d.views.len()>1024 {return Err(DataFlowError::Invalid("Host IPC view/FD count".into()));}
    let files=fds.into_iter().map(File::from).collect::<Vec<_>>();let mut used=vec![false;files.len()];
    let mut pool_names = Vec::with_capacity(d.views.len());
    let views=d.views.into_iter().map(|v| {
        let file=files.get(v.fd_index).ok_or_else(||DataFlowError::Invalid("Host view FD index".into()))?;
        used[v.fd_index]=true;
        pool_names.push(v.pool.clone());
        Ok(HostIpcView {file:file.try_clone()?,offset:v.offset,bytes:v.bytes,pool_bytes:v.pool_bytes,pool:v.pool})
    }).collect::<Result<Vec<_>>>()?;
    if used.iter().any(|v|!*v) {return Err(DataFlowError::Invalid("unreferenced Host FD".into()));}
    let descriptor=HostIpcDescriptor {fence_protocol:d.fence_protocol,read_only:d.read_only,views};
    if descriptor.fence_protocol==0 && pool_names.iter().any(Option::is_some) {
        let mut resolved = Vec::with_capacity(pool_names.len());
        let mut seen: std::collections::HashMap<String, Option<std::sync::Arc<super::pool_owner::NativePoolOwner>>> = std::collections::HashMap::new();
        for name_opt in &pool_names {
            let retained = if let Some(pool_name) = name_opt {
                let owner_opt = if let Some(cached) = seen.get(pool_name) {
                    cached.clone()
                } else {
                    let loaded = registry.mapping(pool_name, None).await.ok();
                    seen.insert(pool_name.clone(), loaded.clone());
                    loaded
                };
                match owner_opt {
                    Some(owner) => owner.borrow_host().await.ok(),
                    None => None,
                }
            } else {
                None
            };
            resolved.push(retained);
        }
        if resolved.iter().any(Option::is_some) {
            return if descriptor.read_only {ImportedHostRead::open_mapped_views(descriptor,channel,resolved).map(HostGrant::Read)}
                else {ImportedHostWrite::open_mapped_views(descriptor,channel,resolved).map(HostGrant::Write)};
        }
    }
    if d.read_only {ImportedHostRead::open(descriptor,channel).map(HostGrant::Read)}
    else {ImportedHostWrite::open(descriptor,channel).map(HostGrant::Write)}
}
unsafe fn open_reply_mapped(response:&[u8],fds:Vec<OwnedFd>,channel:UnixStream,mapping:Option<crate::memory::RetainedHostMapping>)->Result<HostGrant> {
    let d=match serde_json::from_slice::<Reply>(response)? {Reply::Ok {data}=>data,Reply::Error {kind,message}=>return Err(DataFlowError::from_wire(&kind,message))};
    if d.fence_protocol>1 || (d.fence_protocol==1 && (!d.views.is_empty() || !fds.is_empty() || d.read_only)) || (d.fence_protocol==0 && (d.views.is_empty() || fds.is_empty())) || d.views.len()>1024 {return Err(DataFlowError::Invalid("Host IPC view/FD count".into()));}
    let files=fds.into_iter().map(File::from).collect::<Vec<_>>();let mut used=vec![false;files.len()];
    let views=d.views.into_iter().map(|v| {
        let file=files.get(v.fd_index).ok_or_else(||DataFlowError::Invalid("Host view FD index".into()))?;
        used[v.fd_index]=true;
        Ok(HostIpcView {file:file.try_clone()?,offset:v.offset,bytes:v.bytes,pool_bytes:v.pool_bytes,pool:v.pool})
    }).collect::<Result<Vec<_>>>()?;
    if used.iter().any(|v|!*v) {return Err(DataFlowError::Invalid("unreferenced Host FD".into()));}
    let descriptor=HostIpcDescriptor {fence_protocol:d.fence_protocol,read_only:d.read_only,views};
    if let Some(mapping)=mapping.filter(|_|descriptor.fence_protocol==0) {
        return if descriptor.read_only {ImportedHostRead::open_mapped(descriptor,channel,mapping).map(HostGrant::Read)}
            else {ImportedHostWrite::open_mapped(descriptor,channel,mapping).map(HostGrant::Write)};
    }
    if d.read_only {ImportedHostRead::open(descriptor,channel).map(HostGrant::Read)}
    else {ImportedHostWrite::open(descriptor,channel).map(HostGrant::Write)}
}

#[cfg(test)]
mod fence_tests {
    use super::*;
    #[test]
    fn versioned_host_fence_without_fds_still_requires_close() {
        use std::io::Read;
        let (local,mut peer)=UnixStream::pair().unwrap();
        let mut grant=unsafe {open_reply(br#"{"status":"ok","data":{"fence_protocol":1,"read_only":false,"views":[]}}"#,vec![],local)}.unwrap();
        assert!(unsafe {grant.views()}.unwrap().is_empty());
        unsafe {grant.close().unwrap();}drop(grant);
        let mut bytes=Vec::new();peer.read_to_end(&mut bytes).unwrap();assert_eq!(bytes,b"D");
    }
    #[test]
    fn empty_tensor_and_unknown_fence_protocols_fail_closed() {
        for data in [r#"{"read_only":false,"views":[]}"#,r#"{"fence_protocol":2,"read_only":false,"views":[]}"#,
            r#"{"fence_protocol":1,"read_only":true,"views":[]}"#] {
            let (local,_peer)=UnixStream::pair().unwrap();
            let response=format!(r#"{{"status":"ok","data":{data}}}"#);
            assert!(unsafe {open_reply(response.as_bytes(),vec![],local)}.is_err());
        }
    }
}
