//! Capability-gated optional GPUDirect Storage (`cuFile` / `libcufile.so`)
//! adapter loaded lazily via `dlopen` with zero compile-time CUDA dependency.
//!
//! Controlled via `OMNI_FLOW_FILE_GDS=auto|on|off` (default `auto`):
//! - `off`: disabled unconditionally.
//! - `auto`: activates only when `DeviceKind::Cuda`, kernel `nvidia-fs` is
//!   active (`/sys/module/nvidia_fs` and `/proc/driver/nvidia-fs/devcount`),
//!   `libcufile.so.0` resolves all symbols, and `cuFileDriverOpen()` succeeds
//!   (never falls into compat bounce mode silently, never creates `cufile.log`
//!   on non-GDS hosts, and never activates on Ascend NPU or CPU-only hosts).
//! - `on`: attempts `cuFileDriverOpen()` even without `/sys/module/nvidia_fs`
//!   for explicit GDS testing on custom mounts.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::{c_int, c_void, CStr};
use std::os::fd::RawFd;
use std::path::Path;
use std::sync::{Arc, OnceLock};

const CU_FILE_HANDLE_TYPE_OPAQUE_FD: c_int = 1;
const CUFILE_BATCH_MODE: c_int = 0;
const CUFILE_OPCODE_READ: c_int = 0;
const CUFILE_OPCODE_WRITE: c_int = 1;
const CUFILE_STATUS_COMPLETE: c_int = 3;
const CUFILE_STATUS_FAILED: c_int = 4;
const MAX_GDS_BATCH_EVENTS: usize = 128;
use super::DIRECT_IO_ALIGNMENT as GDS_ALIGNMENT;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuFileError {
    err: c_int,
    cu_err: c_int,
}

#[repr(C)]
union CuFileHandleUnion {
    fd: c_int,
    handle: *mut c_void,
}

#[repr(C)]
struct CuFileDescr {
    kind: c_int,
    handle: CuFileHandleUnion,
    fs_ops: *const c_void,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GdsMode {
    Auto,
    On,
    Off,
}

fn gds_mode() -> GdsMode {
    match std::env::var("OMNI_FLOW_FILE_GDS")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "off" | "false" | "disabled") => GdsMode::Off,
        Some("1" | "on" | "true" | "enabled") => GdsMode::On,
        _ => GdsMode::Auto,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuFileIoParamsBuf {
    dev_ptr_base: *mut c_void,
    file_offset: i64,
    dev_ptr_offset: i64,
    size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuFileIoParams {
    mode: c_int,
    u: CuFileIoParamsBuf,
    fh: *mut c_void,
    opcode: c_int,
    cookie: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuFileIoEvents {
    cookie: *mut c_void,
    status: c_int,
    ret: usize,
}

type DriverOpenFn = unsafe extern "C" fn() -> CuFileError;
type HandleRegFn = unsafe extern "C" fn(*mut *mut c_void, *mut CuFileDescr) -> CuFileError;
type HandleDeregFn = unsafe extern "C" fn(*mut c_void);
type FileReadFn = unsafe extern "C" fn(*mut c_void, *mut c_void, usize, i64, i64) -> isize;
type FileWriteFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i64, i64) -> isize;
type BufRegFn = unsafe extern "C" fn(*const c_void, usize, c_int) -> CuFileError;
type BufDeregFn = unsafe extern "C" fn(*const c_void) -> CuFileError;
type BatchSetupFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> CuFileError;
type BatchSubmitFn = unsafe extern "C" fn(*mut c_void, u32, *mut CuFileIoParams, u32) -> CuFileError;
type BatchStatusFn = unsafe extern "C" fn(*mut c_void, u32, *mut u32, *mut CuFileIoEvents, *mut libc::timespec) -> CuFileError;
type BatchDestroyFn = unsafe extern "C" fn(*mut c_void);
type CudaSetDeviceFn = unsafe extern "C" fn(c_int) -> c_int;
type CudaGetDeviceFn = unsafe extern "C" fn(*mut c_int) -> c_int;

#[derive(Clone, Copy)]
struct GdsBatchApi {
    setup: BatchSetupFn,
    submit: BatchSubmitFn,
    get_status: BatchStatusFn,
    destroy: BatchDestroyFn,
}

struct GdsHandleGuard {
    ptr: *mut c_void,
    deregister: HandleDeregFn,
}

unsafe impl Send for GdsHandleGuard {}
unsafe impl Sync for GdsHandleGuard {}

impl Drop for GdsHandleGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.deregister)(self.ptr); }
        }
    }
}

struct GdsApi {
    _library: *mut c_void,
    _cudart: *mut c_void,
    cuda_set_device: Option<CudaSetDeviceFn>,
    cuda_get_device: Option<CudaGetDeviceFn>,
    handle_register: HandleRegFn,
    handle_deregister: HandleDeregFn,
    read: FileReadFn,
    write: FileWriteFn,
    buf_register: Option<BufRegFn>,
    buf_deregister: Option<BufDeregFn>,
    batch: Option<GdsBatchApi>,
    /// Maps `RawFd -> Some(Arc<GdsHandleGuard>)` when registered, or `None` when
    /// `cuFileHandleRegister` rejected this fd (negative cache prevents
    /// repeated expensive failures on unsupported filesystems/mounts).
    handles: Mutex<HashMap<RawFd, Option<Arc<GdsHandleGuard>>>>,
}

unsafe impl Send for GdsApi {}
unsafe impl Sync for GdsApi {}

unsafe fn load_sym<T>(lib: *mut c_void, name: &CStr) -> Option<T> {
    let ptr = libc::dlsym(lib, name.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

struct CudaDeviceGuard {
    set_device: Option<CudaSetDeviceFn>,
    prev_device: Option<c_int>,
}

impl Drop for CudaDeviceGuard {
    fn drop(&mut self) {
        if let (Some(set_device), Some(prev)) = (self.set_device, self.prev_device) {
            unsafe {
                let _ = set_device(prev);
            }
        }
    }
}

impl GdsApi {
    fn try_open() -> Option<Self> {
        let mode = gds_mode();
        if mode == GdsMode::Off {
            return None;
        }
        if mode == GdsMode::Auto
            && (!Path::new("/sys/module/nvidia_fs").is_dir()
                || !Path::new("/proc/driver/nvidia-fs/devcount").is_file())
        {
            return None;
        }
        let names: [&CStr; 2] = [c"libcufile.so.0", c"libcufile.so"];
        let mut lib = std::ptr::null_mut();
        for name in names {
            lib = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return None;
        }
        let (driver_open, handle_register, handle_deregister, read, write) = unsafe {
            let Some(driver_open) = load_sym::<DriverOpenFn>(lib, c"cuFileDriverOpen") else {
                libc::dlclose(lib);
                return None;
            };
            let Some(handle_register) = load_sym::<HandleRegFn>(lib, c"cuFileHandleRegister") else {
                libc::dlclose(lib);
                return None;
            };
            let Some(handle_deregister) = load_sym::<HandleDeregFn>(lib, c"cuFileHandleDeregister") else {
                libc::dlclose(lib);
                return None;
            };
            let Some(read) = load_sym::<FileReadFn>(lib, c"cuFileRead") else {
                libc::dlclose(lib);
                return None;
            };
            let Some(write) = load_sym::<FileWriteFn>(lib, c"cuFileWrite") else {
                libc::dlclose(lib);
                return None;
            };
            (driver_open, handle_register, handle_deregister, read, write)
        };
        let status = unsafe { driver_open() };
        if status.err != 0 {
            unsafe { libc::dlclose(lib); }
            return None;
        }
        let mut cudart = std::ptr::null_mut();
        for name in [c"libcudart.so.12", c"libcudart.so.13", c"libcudart.so"] {
            cudart = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !cudart.is_null() {
                break;
            }
        }
        let cuda_set_device = if !cudart.is_null() {
            unsafe { load_sym::<CudaSetDeviceFn>(cudart, c"cudaSetDevice") }
        } else {
            None
        };
        let cuda_get_device = if !cudart.is_null() {
            unsafe { load_sym::<CudaGetDeviceFn>(cudart, c"cudaGetDevice") }
        } else {
            None
        };
        let (buf_register, buf_deregister, batch) = unsafe {
            let br = load_sym::<BufRegFn>(lib, c"cuFileBufRegister");
            let bd = load_sym::<BufDeregFn>(lib, c"cuFileBufDeregister");
            let setup = load_sym::<BatchSetupFn>(lib, c"cuFileBatchIOSetUp");
            let submit = load_sym::<BatchSubmitFn>(lib, c"cuFileBatchIOSubmit");
            let status = load_sym::<BatchStatusFn>(lib, c"cuFileBatchIOGetStatus");
            let destroy = load_sym::<BatchDestroyFn>(lib, c"cuFileBatchIODestroy");
            let batch = match (setup, submit, status, destroy) {
                (Some(setup), Some(submit), Some(get_status), Some(destroy)) => {
                    Some(GdsBatchApi { setup, submit, get_status, destroy })
                }
                _ => None,
            };
            (br, bd, batch)
        };
        Some(Self {
            _library: lib,
            _cudart: cudart,
            cuda_set_device,
            cuda_get_device,
            handle_register,
            handle_deregister,
            read,
            write,
            buf_register,
            buf_deregister,
            batch,
            handles: Mutex::new(HashMap::new()),
        })
    }

    fn bind_device(&self, device_ordinal: u32) -> Option<CudaDeviceGuard> {
        let Some(set_device) = self.cuda_set_device else {
            return (device_ordinal == 0).then_some(CudaDeviceGuard {
                set_device: None,
                prev_device: None,
            });
        };
        let target = device_ordinal as c_int;
        let prev = self.cuda_get_device.and_then(|get_device| {
            let mut cur: c_int = -1;
            (unsafe { get_device(&mut cur) } == 0 && cur >= 0 && cur != target).then_some(cur)
        });
        if unsafe { set_device(target) != 0 } {
            return None;
        }
        Some(CudaDeviceGuard {
            set_device: Some(set_device),
            prev_device: prev,
        })
    }

    fn ensure_handle(&self, fd: RawFd) -> Option<Arc<GdsHandleGuard>> {
        {
            let handles = self.handles.lock();
            if let Some(cached) = handles.get(&fd) {
                return cached.clone();
            }
        }
        let mut descr = CuFileDescr {
            kind: CU_FILE_HANDLE_TYPE_OPAQUE_FD,
            handle: CuFileHandleUnion { fd },
            fs_ops: std::ptr::null(),
        };
        let mut cf_handle: *mut c_void = std::ptr::null_mut();
        let status = unsafe { (self.handle_register)(&mut cf_handle, &mut descr) };
        if status.err != 0 || cf_handle.is_null() {
            self.handles.lock().entry(fd).or_insert(None);
            return None;
        }
        let guard = Arc::new(GdsHandleGuard {
            ptr: cf_handle,
            deregister: self.handle_deregister,
        });
        let mut handles = self.handles.lock();
        if let Some(existing) = handles.get(&fd).and_then(|entry| entry.as_ref()) {
            let winner = Arc::clone(existing);
            drop(handles);
            drop(guard);
            return Some(winner);
        }
        handles.insert(fd, Some(Arc::clone(&guard)));
        Some(guard)
    }

    pub(in crate::memory) fn deregister_fd(&self, fd: RawFd) {
        let removed = self.handles.lock().remove(&fd);
        drop(removed);
    }
}

static GDS: OnceLock<Option<GdsApi>> = OnceLock::new();

fn runtime() -> Option<&'static GdsApi> {
    GDS.get_or_init(GdsApi::try_open).as_ref()
}

#[inline]
pub(in crate::memory) fn is_available(kind: crate::memory::DeviceKind) -> bool {
    matches!(kind, crate::memory::DeviceKind::Cuda) && runtime().is_some()
}

pub(in crate::memory) fn deregister_fd_if_active(fd: RawFd) {
    if let Some(Some(api)) = GDS.get() {
        api.deregister_fd(fd);
    }
}

/// Attempt a direct NVMe -> CUDA device memory read via `cuFileRead`.
/// Returns `true` only if every byte transferred cleanly via GDS; `false`
/// signals the caller to execute the standard 2-wave staged pipeline.
pub(in crate::memory) fn try_read_to_device(
    kind: crate::memory::DeviceKind,
    device_ordinal: u32,
    fd: RawFd,
    file_offset: u64,
    dev_ptr: u64,
    bytes: usize,
) -> bool {
    if !matches!(kind, crate::memory::DeviceKind::Cuda)
        || bytes == 0
        || dev_ptr == 0
        || (dev_ptr as usize & (GDS_ALIGNMENT - 1)) != 0
        || (file_offset as usize & (GDS_ALIGNMENT - 1)) != 0
        || (bytes & (GDS_ALIGNMENT - 1)) != 0
    {
        return false;
    }
    let Some(api) = runtime() else {
        return false;
    };
    let Some(_device_guard) = api.bind_device(device_ordinal) else {
        return false;
    };
    let Some(handle) = api.ensure_handle(fd) else {
        return false;
    };
    let rc = unsafe { (api.read)(handle.ptr, dev_ptr as *mut c_void, bytes, file_offset as i64, 0) };
    rc >= 0 && (rc as usize) == bytes
}

/// Attempt a direct CUDA device memory -> NVMe write via `cuFileWrite`.
/// Returns `true` only if every byte transferred cleanly via GDS.
pub(in crate::memory) fn try_write_from_device(
    kind: crate::memory::DeviceKind,
    device_ordinal: u32,
    fd: RawFd,
    file_offset: u64,
    dev_ptr: u64,
    bytes: usize,
) -> bool {
    if !matches!(kind, crate::memory::DeviceKind::Cuda)
        || bytes == 0
        || dev_ptr == 0
        || (dev_ptr as usize & (GDS_ALIGNMENT - 1)) != 0
        || (file_offset as usize & (GDS_ALIGNMENT - 1)) != 0
        || (bytes & (GDS_ALIGNMENT - 1)) != 0
    {
        return false;
    }
    let Some(api) = runtime() else {
        return false;
    };
    let Some(_device_guard) = api.bind_device(device_ordinal) else {
        return false;
    };
    let Some(handle) = api.ensure_handle(fd) else {
        return false;
    };
    let rc = unsafe { (api.write)(handle.ptr, dev_ptr as *const c_void, bytes, file_offset as i64, 0) };
    rc >= 0 && (rc as usize) == bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gds_is_strictly_gated_to_cuda_and_fails_closed_on_npu() {
        deregister_fd_if_active(-1);
        assert!(GDS.get().is_none(), "deregister_fd_if_active must not eagerly initialize GDS");
        assert!(!is_available(crate::memory::DeviceKind::Npu));
        assert!(!try_read_to_device(crate::memory::DeviceKind::Npu, 0, 0, 0, 4096, 4096));
        assert!(!try_write_from_device(crate::memory::DeviceKind::Npu, 0, 0, 0, 4096, 4096));
    }
}
/// Optional batch descriptor for `cuFileBatchIOSubmit` (CUDA-only).
#[derive(Clone, Copy)]
pub(in crate::memory) struct GdsBatchOp {
    pub fd: RawFd,
    pub file_offset: u64,
    pub dev_ptr: u64,
    pub bytes: usize,
    pub is_write: bool,
}

/// Attempt batched GPU Direct Storage execution via `cuFileBatchIOSubmit` for
/// one CUDA device ordinal. Returns `Some(per_op_success)` if the batch API ran,
/// or `None` when batch GDS is unavailable (caller falls back to per-op GDS).
pub(in crate::memory) fn try_execute_batch(
    kind: crate::memory::DeviceKind,
    device_ordinal: u32,
    ops: &[GdsBatchOp],
) -> Option<Vec<bool>> {
    if !matches!(kind, crate::memory::DeviceKind::Cuda) || ops.len() < 2 {
        return None;
    }
    let api = runtime()?;
    let batch_api = api.batch?;
    let _device_guard = api.bind_device(device_ordinal)?;
    let mut out = vec![false; ops.len()];
    for (chunk_idx, chunk) in ops.chunks(MAX_GDS_BATCH_EVENTS).enumerate() {
        let base_idx = chunk_idx * MAX_GDS_BATCH_EVENTS;
        let mut handles = Vec::with_capacity(chunk.len());
        let mut params = Vec::with_capacity(chunk.len());
        let mut valid_indices = Vec::with_capacity(chunk.len());
        for (i, op) in chunk.iter().enumerate() {
            if op.bytes == 0
                || op.dev_ptr == 0
                || (op.dev_ptr as usize & (GDS_ALIGNMENT - 1)) != 0
                || (op.file_offset as usize & (GDS_ALIGNMENT - 1)) != 0
                || (op.bytes & (GDS_ALIGNMENT - 1)) != 0
            {
                continue;
            }
            let Some(handle) = api.ensure_handle(op.fd) else {
                continue;
            };
            params.push(CuFileIoParams {
                mode: CUFILE_BATCH_MODE,
                u: CuFileIoParamsBuf {
                    dev_ptr_base: op.dev_ptr as *mut c_void,
                    file_offset: op.file_offset as i64,
                    dev_ptr_offset: 0,
                    size: op.bytes,
                },
                fh: handle.ptr,
                opcode: if op.is_write { CUFILE_OPCODE_WRITE } else { CUFILE_OPCODE_READ },
                cookie: (i + 1) as *mut c_void,
            });
            handles.push(handle);
            valid_indices.push(i);
        }
        if params.is_empty() {
            continue;
        }
        let mut batch_handle: *mut c_void = std::ptr::null_mut();
        let setup_err = unsafe { (batch_api.setup)(&mut batch_handle, params.len() as u32) };
        if setup_err.err != 0 || batch_handle.is_null() {
            return None;
        }
        let sub_err = unsafe { (batch_api.submit)(batch_handle, params.len() as u32, params.as_mut_ptr(), 0) };
        if sub_err.err != 0 {
            unsafe { (batch_api.destroy)(batch_handle); }
            return None;
        }
        let mut events = vec![
            CuFileIoEvents {
                cookie: std::ptr::null_mut(),
                status: 0,
                ret: 0,
            };
            params.len()
        ];
        let mut done = 0usize;
        while done < params.len() {
            let mut nr = (params.len() - done) as u32;
            let st_err = unsafe {
                (batch_api.get_status)(
                    batch_handle,
                    1,
                    &mut nr,
                    events[done..].as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if st_err.err != 0 || nr == 0 {
                break;
            }
            for ev in &events[done..done + nr as usize] {
                let slot = (ev.cookie as usize).checked_sub(1);
                if let Some(i) = slot.filter(|&i| i < chunk.len()) {
                    if ev.status == CUFILE_STATUS_COMPLETE && ev.ret == chunk[i].bytes {
                        out[base_idx + i] = true;
                    } else if ev.status == CUFILE_STATUS_FAILED {
                        out[base_idx + i] = false;
                    }
                }
            }
            done += nr as usize;
        }
        unsafe { (batch_api.destroy)(batch_handle); }
        drop(handles);
        let _ = valid_indices;
    }
    Some(out)
}

#[allow(dead_code)]
pub(in crate::memory) fn try_register_device_buffer(
    kind: crate::memory::DeviceKind,
    device_ordinal: u32,
    dev_ptr: u64,
    bytes: usize,
) -> bool {
    if !matches!(kind, crate::memory::DeviceKind::Cuda) || dev_ptr == 0 || bytes == 0 {
        return false;
    }
    let Some(api) = runtime() else { return false; };
    let Some(reg) = api.buf_register else { return false; };
    let Some(_guard) = api.bind_device(device_ordinal) else { return false; };
    unsafe { reg(dev_ptr as *const c_void, bytes, 0).err == 0 }
}

#[allow(dead_code)]
pub(in crate::memory) fn deregister_device_buffer_if_active(
    kind: crate::memory::DeviceKind,
    device_ordinal: u32,
    dev_ptr: u64,
) {
    if !matches!(kind, crate::memory::DeviceKind::Cuda) || dev_ptr == 0 {
        return;
    }
    if let Some(Some(api)) = GDS.get() {
        if let Some(dereg) = api.buf_deregister {
            if let Some(_guard) = api.bind_device(device_ordinal) {
                unsafe { let _ = dereg(dev_ptr as *const c_void); }
            }
        }
    }
}
