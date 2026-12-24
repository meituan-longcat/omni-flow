//! Dynamically loaded CUDA Driver API. No toolkit, Python or runtime linkage.
use crate::types::{DataFlowError, Result};
use std::ffi::{c_int, c_uint, c_void, CStr};

pub(super) type Handle = *mut c_void;
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct IpcHandle { pub bytes: [u8; 64] }
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Uuid { pub bytes: [u8; 16] }
pub(super) struct Library(pub(super) Handle);
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Drop for Library {
    fn drop(&mut self) { if !self.0.is_null() { unsafe { libc::dlclose(self.0); } } }
}
macro_rules! api {
    ($($name:ident : $ty:ty => $symbol:literal),+ $(,)?) => {
        pub(super) struct Api {
            $(pub $name: $ty,)+
            pub(super) event_rearm: Option<unsafe extern "C" fn(Handle) -> c_int>,
            pub(super) host_register_override: Option<HostRegisterApi>,
            pub(super) _library: Library,
        }
        impl Api {
            pub fn load() -> Result<Self> {
                let handle = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if handle.is_null() { return Err(DataFlowError::Transfer(format!("CUDA driver load: {}", loader_error()))); }
                let library = Library(handle);
                $(let $name = unsafe {
                    let symbol = libc::dlsym(handle, concat!($symbol, "\0").as_ptr().cast());
                    if symbol.is_null() { return Err(DataFlowError::Transfer(format!("missing CUDA symbol {}", $symbol))); }
                    std::mem::transmute::<Handle, $ty>(symbol)
                };)+
                Ok(Self { $($name,)+ event_rearm: None, host_register_override: None, _library: library })
            }
        }
    }
}
fn loader_error() -> String {
    let error = unsafe { libc::dlerror() };
    if error.is_null() { "unknown loader error".into() }
    else { unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned() }
}
api! {
    init: unsafe extern "C" fn(c_uint) -> c_int => "cuInit",
    device: unsafe extern "C" fn(*mut c_int, c_int) -> c_int => "cuDeviceGet",
    retain: unsafe extern "C" fn(*mut Handle, c_int) -> c_int => "cuDevicePrimaryCtxRetain",
    release: unsafe extern "C" fn(c_int) -> c_int => "cuDevicePrimaryCtxRelease_v2",
    push: unsafe extern "C" fn(Handle) -> c_int => "cuCtxPushCurrent_v2",
    pop: unsafe extern "C" fn(*mut Handle) -> c_int => "cuCtxPopCurrent_v2",
    allocate: unsafe extern "C" fn(*mut u64, usize) -> c_int => "cuMemAlloc_v2",
    free: unsafe extern "C" fn(u64) -> c_int => "cuMemFree_v2",
    host_allocate: unsafe extern "C" fn(*mut Handle, usize, c_uint) -> c_int => "cuMemHostAlloc",
    host_free: unsafe extern "C" fn(Handle) -> c_int => "cuMemFreeHost",
    stream: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int => "cuStreamCreate",
    stream_free: unsafe extern "C" fn(Handle) -> c_int => "cuStreamDestroy_v2",
    stream_callback: unsafe extern "C" fn(Handle, unsafe extern "C" fn(Handle, c_int, Handle), Handle, c_uint) -> c_int => "cuStreamAddCallback",
    synchronize: unsafe extern "C" fn(Handle) -> c_int => "cuStreamSynchronize",
    context_synchronize:unsafe extern "C" fn()->c_int => "cuCtxSynchronize",
    stream_context: unsafe extern "C" fn(Handle, *mut Handle) -> c_int => "cuStreamGetCtx",
    event_create: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int => "cuEventCreate",
    event_record: unsafe extern "C" fn(Handle, Handle) -> c_int => "cuEventRecord",
    stream_wait_event: unsafe extern "C" fn(Handle, Handle, c_uint) -> c_int => "cuStreamWaitEvent",
    event_query: unsafe extern "C" fn(Handle) -> c_int => "cuEventQuery",
    event_free: unsafe extern "C" fn(Handle) -> c_int => "cuEventDestroy_v2",
    uuid: unsafe extern "C" fn(*mut Uuid, c_int) -> c_int => "cuDeviceGetUuid_v2",
    memory_export: unsafe extern "C" fn(*mut IpcHandle, u64) -> c_int => "cuIpcGetMemHandle",
    memory_import: unsafe extern "C" fn(*mut u64, IpcHandle, c_uint) -> c_int => "cuIpcOpenMemHandle",
    memory_close: unsafe extern "C" fn(u64) -> c_int => "cuIpcCloseMemHandle",
    event_export: unsafe extern "C" fn(*mut IpcHandle, Handle) -> c_int => "cuIpcGetEventHandle",
    event_import: unsafe extern "C" fn(*mut Handle, IpcHandle) -> c_int => "cuIpcOpenEventHandle",
    h2d: unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> c_int => "cuMemcpyHtoDAsync_v2",
    d2h: unsafe extern "C" fn(Handle, u64, usize, Handle) -> c_int => "cuMemcpyDtoHAsync_v2",
    d2d: unsafe extern "C" fn(u64, u64, usize, Handle) -> c_int => "cuMemcpyDtoDAsync_v2",
    peer: unsafe extern "C" fn(u64, Handle, u64, Handle, usize, Handle) -> c_int => "cuMemcpyPeerAsync",
}
pub(super) fn check(code: c_int, operation: &str) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(DataFlowError::Transfer(format!("device {operation}: {code}"))) }
}

#[derive(Clone,Copy)]
pub(super) struct DirectApi {
    pub attribute:unsafe extern "C" fn(*mut c_int,c_int,c_int)->c_int,
    pub sync_memops:unsafe extern "C" fn(*const c_void,c_int,u64)->c_int,
    pub flush:unsafe extern "C" fn(c_int,c_int)->c_int,
}
impl Api {
    pub fn direct_api(&self)->Option<DirectApi> {
        if self._library.0.is_null() {return None;}
        unsafe {
            let attribute=libc::dlsym(self._library.0,c"cuDeviceGetAttribute".as_ptr());
            let sync=libc::dlsym(self._library.0,c"cuPointerSetAttribute".as_ptr());
            let flush=libc::dlsym(self._library.0,c"cuFlushGPUDirectRDMAWrites".as_ptr());
            if attribute.is_null() || sync.is_null() || flush.is_null() {return None;}
            Some(DirectApi {attribute:std::mem::transmute::<Handle,unsafe extern "C" fn(*mut c_int,c_int,c_int)->c_int>(attribute),
                sync_memops:std::mem::transmute::<Handle,unsafe extern "C" fn(*const c_void,c_int,u64)->c_int>(sync),
                flush:std::mem::transmute::<Handle,unsafe extern "C" fn(c_int,c_int)->c_int>(flush)})
        }
    }
    pub fn strided_peer_api(&self) -> Option<StridedPeerApi> {
        if self._library.0.is_null() { return None; }
        unsafe {
            let host_ptr = libc::dlsym(self._library.0, c"cuMemHostGetDevicePointer_v2".as_ptr());
            if host_ptr.is_null() { return None; }
            let can_peer = libc::dlsym(self._library.0, c"cuDeviceCanAccessPeer".as_ptr());
            let enable_peer = libc::dlsym(self._library.0, c"cuCtxEnablePeerAccess".as_ptr());
            Some(StridedPeerApi {
                host_device_ptr: std::mem::transmute::<Handle, unsafe extern "C" fn(*mut u64, Handle, c_uint) -> c_int>(host_ptr),
                can_access_peer: (!can_peer.is_null()).then(|| std::mem::transmute::<Handle, unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int>(can_peer)),
                enable_peer_access: (!enable_peer.is_null()).then(|| std::mem::transmute::<Handle, unsafe extern "C" fn(Handle, c_uint) -> c_int>(enable_peer)),
            })
        }
    }
    pub fn host_register_api(&self) -> Option<HostRegisterApi> {
        if let Some(override_api) = self.host_register_override {
            return Some(override_api);
        }
        if self._library.0.is_null() { return None; }
        unsafe {
            let register = libc::dlsym(self._library.0, c"cuMemHostRegister_v2".as_ptr());
            let unregister = libc::dlsym(self._library.0, c"cuMemHostUnregister".as_ptr());
            if register.is_null() || unregister.is_null() { return None; }
            Some(HostRegisterApi {
                register: std::mem::transmute::<Handle, unsafe extern "C" fn(Handle, usize, c_uint) -> c_int>(register),
                unregister: std::mem::transmute::<Handle, unsafe extern "C" fn(Handle) -> c_int>(unregister),
            })
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct HostRegisterApi {
    pub register: unsafe extern "C" fn(Handle, usize, c_uint) -> c_int,
    pub unregister: unsafe extern "C" fn(Handle) -> c_int,
}

#[derive(Clone, Copy)]
pub(super) struct StridedPeerApi {
    pub host_device_ptr: unsafe extern "C" fn(*mut u64, Handle, c_uint) -> c_int,
    pub can_access_peer: Option<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int>,
    pub enable_peer_access: Option<unsafe extern "C" fn(Handle, c_uint) -> c_int>,
}

#[cfg(test)]
#[path = "faults.rs"]
pub(in crate::memory) mod faults;
