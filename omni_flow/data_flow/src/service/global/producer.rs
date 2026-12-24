//! Trusted native producer adapter. No tensor bytes travel through JSON.
use crate::{memory::{DeviceIpcDescriptor,ImportedDeviceWrite},types::{DataFlowError,Result}};
use super::protocol::{ProducerAttach,producer_socket};
use serde::Deserialize;
use std::{os::unix::net::UnixStream,path::Path,time::Duration};

#[derive(Deserialize)]
#[serde(tag="status",rename_all="snake_case",deny_unknown_fields)]
enum Reply {Ok {data:DeviceIpcDescriptor},Error {kind:String,message:String}}

/// Connect once to a trusted local MM. The timeout bounds only the handshake;
/// the imported native grant has no business timeout or automatic reconnect.
///
/// # Safety
/// Socket belongs to the trusted MM. The caller obeys ImportedDeviceWrite's
/// stream/pointer lifetime contract and does not fork or replay this grant.
pub unsafe fn attach(socket:&Path,request:&ProducerAttach,ordinal:u32,timeout:Duration)->Result<ImportedDeviceWrite> {
    attach_with(socket,request,ordinal,timeout,ImportedDeviceWrite::open)
}
pub(super) unsafe fn attach_with<T>(socket:&Path,request:&ProducerAttach,ordinal:u32,timeout:Duration,
    import:unsafe fn(DeviceIpcDescriptor,u32,UnixStream)->Result<T>)->Result<T> {
    omni_native_runtime::task::block_on(attach_with_async(socket,request,ordinal,timeout,import))
}
/// # Safety
/// Same trusted MM and CUDA stream lifetime requirements as attach.
/// Only the socket handshake suspends; importing the CUDA descriptor is native
/// driver work and never executes Python or fabricates producer completion.
pub async unsafe fn attach_async(socket:&Path,request:&ProducerAttach,ordinal:u32,timeout:Duration)->Result<ImportedDeviceWrite> {
    attach_with_async(socket,request,ordinal,timeout,ImportedDeviceWrite::open).await
}
pub(super) async unsafe fn attach_with_async<T>(socket:&Path,request:&ProducerAttach,ordinal:u32,timeout:Duration,
    import:unsafe fn(DeviceIpcDescriptor,u32,UnixStream)->Result<T>)->Result<T> {
    if timeout.is_zero() || timeout>Duration::from_secs(60) {
        return Err(DataFlowError::Invalid("producer handshake timeout".into()));
    }
    #[derive(serde::Serialize)]
    struct Wire<'a> {
        #[serde(flatten)]
        inner: &'a ProducerAttach,
        #[serde(skip_serializing_if = "Option::is_none")]
        peer_tgid: Option<i32>,
    }
    let wire = Wire { inner: request, peer_tgid: crate::memory::current_ipc_peer_id() };
    let mut frame=serde_json::to_vec(&wire)?;frame.push(b'\n');
    let mut input=Vec::new();let mut bytes=[0;4096];
    let (channel,response)=omni_native_runtime::io::unix::handshake(
        producer_socket(socket),frame,timeout,move |fd| {
            use std::os::fd::AsRawFd;
            let n=libc::recv(fd.as_raw_fd(),bytes.as_mut_ptr().cast(),bytes.len(),libc::MSG_DONTWAIT);
            if n<0 {return Err(std::io::Error::last_os_error());}
            if n==0 {return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof,"producer handshake unavailable"));}
            input.extend_from_slice(&bytes[..n as usize]);
            if input.len()>256*1024 {return Ok(Some(Err(DataFlowError::Invalid("oversized producer descriptor".into()))));}
            if let Some(end)=input.iter().position(|b|*b==b'\n') {
                if end+1!=input.len() {return Ok(Some(Err(DataFlowError::Invalid("extra producer descriptor bytes".into()))));}
                return Ok(Some(serde_json::from_slice::<Reply>(&input).map_err(DataFlowError::from)));
            }
            Ok(None)
        }).await?;
    let result=(|| {
        let descriptor=match response? {
            Reply::Ok {data}=>data,
            Reply::Error {kind,message}=>return Err(DataFlowError::from_wire(&kind,message)),
        };
        import(descriptor,ordinal,channel.try_clone()?)
    })();
    if result.is_err() {let _=channel.shutdown(std::net::Shutdown::Both);}
    result
}
