//! Shared native grant attachment for compute, engine and Python adapters.
//! This selects an existing MM grant; it owns no additional allocation state.
use crate::{sdk::host::{self,HostGrant},
    service::{producer,reader,protocol::{ProducerAttach,HostAttach}},
    memory::{ImportedDeviceRead,ImportedDeviceWrite},types::{DataFlowError,Result}};
use std::{path::Path,time::Duration};

/// The original backend owns its mapping, channel and physical completion.
/// Dropping this enum is not a substitute for closing/joining that backend.
pub enum Backend {
    Host(HostGrant),
    DeviceRead(ImportedDeviceRead),
    DeviceWrite(ImportedDeviceWrite),
}

/// Attach a reader or producer without acquiring Python objects or the GIL.
/// The capability's existing MM operation remains the sole resource authority.
///
/// # Safety
/// The socket must identify a trusted local MM. Retain the returned backend and
/// its backing owners through all accesses. Host views are synchronous CPU-only:
/// respect read-only and join all users before close. Device grants require the
/// correct CUDA ordinal, their stream completion event and physical drain before
/// reuse; an attach/transport/cancellation acknowledgement is not a CUDA fence.
/// Unconfirmed completion must retain/quarantine the original resources. The
/// native handshake retains its owned work when an observing future is dropped.
pub async unsafe fn attach_backend_async(socket:&Path,attach:&ProducerAttach,ordinal:u32,is_host:bool,read_only:bool)
    ->Result<Backend> {
    attach_backend_with_registry_async(socket,attach,ordinal,is_host,read_only,None).await
}
/// # Safety
/// Same contract as `attach_backend_async`, reusing process-retained Host pool
/// mappings from `client`'s `NativePoolRegistry` when available.
pub async unsafe fn attach_backend_with_client_async(
    client:&super::RpcClient,
    attach:&ProducerAttach,
    ordinal:u32,
    is_host:bool,
    read_only:bool,
) -> Result<Backend> {
    attach_backend_with_registry_async(client.socket(),attach,ordinal,is_host,read_only,client.pool_registry()).await
}
async unsafe fn attach_backend_with_registry_async(
    socket:&Path,
    attach:&ProducerAttach,
    ordinal:u32,
    is_host:bool,
    read_only:bool,
    registry:Option<std::sync::Arc<super::pool_owner::NativePoolRegistry>>,
) -> Result<Backend> {
    if is_host {
        let grant=unsafe {host::attach_with_registry_async(socket,&HostAttach {owner:attach.owner,request:attach.request,
            operation:attach.operation,participant:attach.participant,host:true},Duration::from_secs(30),registry).await}?;
        if grant.read_only()!=read_only {
            return Err(DataFlowError::Invalid("Host grant access differs from requested tensor view".into()));
        }
        Ok(Backend::Host(grant))
    } else if read_only {
        unsafe {reader::attach_async(socket,attach,ordinal,Duration::from_secs(30)).await}.map(Backend::DeviceRead)
    } else {
        unsafe {producer::attach_async(socket,attach,ordinal,Duration::from_secs(30)).await}.map(Backend::DeviceWrite)
    }
}
