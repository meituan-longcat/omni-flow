use crate::types::Result;
use std::any::Any;

/// Backing ownership is independent of how bytes can be accessed. A Device
/// backing need not (and must not) expose its device pointer as a Host slice.
pub(super) trait Backing: Send + Sync {
    /// Only called after the original pool proves no allocations, mappings or
    /// IO pins remain. Return success only after checked physical teardown.
    fn retire(&mut self)->Result<()> {Ok(())}
    fn healthy(&self) -> bool { true }
    fn byte_io(&self) -> Option<&dyn ByteStorage> { None }
    fn device_io(&self) -> Option<&super::backends::device::Device> { None }
    fn registered_host(&self, _slot: usize) -> Option<crate::transfer_engine::NativeBuffer> { None }
    fn registered_range(&self,slot:usize,bytes:usize)->Option<crate::transfer_engine::NativeBuffer> {
        let buffer=self.registered_host(slot)?;buffer.slice(0,bytes).ok()
    }
    fn registered_range_at(&self, _byte_offset: usize, _bytes: usize) -> Option<crate::transfer_engine::NativeBuffer> { None }
    fn host_file(&self)->Option<&std::fs::File> {None}
    fn host_address(&self)->Option<usize> {None}
    fn cuda_pinned_host_address(&self, _ordinal: u32) -> Option<usize> { None }
    fn cuda_mapped_host_device_ptr(&self, _ordinal: u32) -> Option<u64> { None }
    fn total_bytes(&self) -> Option<usize> { None }
}

/// Trusted synchronous byte IO capability, not the future Device submission
/// interface. Returning (including Err) guarantees no outstanding access.
/// Slot ownership, bounds, access modes and admission are enforced by Pool.
pub(super) trait ByteStorage: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    /// Only mapped CPU memory may run inline on the native readiness worker.
    /// File syscalls use the shared owned native IO lane with the original pin.
    fn blocking_io(&self)->bool {true}
    fn read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<()>;
    /// True only when all bytes completed without waiting for IO. False may
    /// leave a partial prefix in the scratch buffer, but never outstanding IO.
    fn try_read(&self, _slot: usize, _offset: usize, _bytes: &mut [u8]) -> Result<bool> { Ok(false) }
    fn write(&self, slot: usize, offset: usize, bytes: &[u8]) -> Result<()>;
    fn flush(&self) -> Result<()>;
    fn read_at_byte(&self, _byte_offset: usize, _bytes: &mut [u8]) -> Result<()> {
        Err(crate::types::DataFlowError::Invalid("byte-offset read unsupported by backing".into()))
    }
    fn try_read_at_byte(&self, _byte_offset: usize, _bytes: &mut [u8]) -> Result<bool> { Ok(false) }
    fn write_at_byte(&self, _byte_offset: usize, _bytes: &[u8]) -> Result<()> {
        Err(crate::types::DataFlowError::Invalid("byte-offset write unsupported by backing".into()))
    }

    /// None means no direct route; errors must not trigger another copy attempt.
    fn copy_to(&self, _source: usize, _target: &dyn ByteStorage, _slot: usize) -> Option<Result<()>> {
        None
    }
    /// Shared physical durability identity for packed multi-component volumes
    /// so one `fdatasync` flushes all components sharing the same backing.
    fn flush_identity(&self) -> Option<usize> {
        None
    }
    /// When backed by a shared slot-major `PackedFileVolume`, exposes the
    /// backing volume and this component's byte offset within each logical slot
    /// so `device_io` can coalesce aligned components into one vectored `O_DIRECT`
    /// `preadv`/`pwritev` transfer.
    fn packed_file_slice(&self) -> Option<(&super::backends::file::PackedFileVolume, usize)> {
        None
    }
    /// Returns `(direct_fd, file_byte_offset)` when this storage backs a 4K-aligned
    /// `O_DIRECT` file region for batch `io_uring` or optional `cuFile` GDS IO.
    fn direct_fd_at(&self, _slot: usize, _offset: usize, _len: usize) -> Option<(std::os::fd::RawFd, u64)> {
        None
    }
}
