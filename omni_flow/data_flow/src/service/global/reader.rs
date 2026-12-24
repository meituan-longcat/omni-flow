//! Same private native channel and shared IPC mapping; read-only grant adapter.
use crate::{memory::ImportedDeviceRead,types::Result};
use super::protocol::ProducerAttach;
use std::{path::Path,time::Duration};
/// # Safety
/// Trusted local MM. Obey the read-only pointer/stream lifetime contract;
/// descriptor access is checked before import, never promoted to a writer.
pub unsafe fn attach(socket:&Path,request:&ProducerAttach,ordinal:u32,timeout:Duration)->Result<ImportedDeviceRead> {
    super::producer::attach_with(socket,request,ordinal,timeout,ImportedDeviceRead::open)
}

/// # Safety
/// Same descriptor access and stream lifetime requirements as attach.
pub async unsafe fn attach_async(socket:&Path,request:&ProducerAttach,ordinal:u32,timeout:Duration)->Result<ImportedDeviceRead> {
    super::producer::attach_with_async(socket,request,ordinal,timeout,ImportedDeviceRead::open).await
}
