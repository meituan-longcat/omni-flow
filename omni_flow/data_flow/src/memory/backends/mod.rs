pub(in crate::memory) const DIRECT_IO_ALIGNMENT: usize = 4096;
pub(in crate::memory) const MAX_IOV_COUNT: usize = 1024;

pub(super) mod file;
pub(super) mod gds;
pub(super) mod host;
pub(super) mod io_uring;
pub(super) mod device;
