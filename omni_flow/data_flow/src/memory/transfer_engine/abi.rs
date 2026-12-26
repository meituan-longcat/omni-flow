//! Mooncake v0.3.14 C ABI plus pinned completion and transport safety markers.
//! Never loads Python bindings or accepts an SDK missing either contract.
use crate::types::{DataFlowError, Result};
use std::{ffi::{c_char, c_int, c_void, CStr, CString}, os::unix::ffi::OsStrExt, path::Path};

#[repr(C)]
pub(super) struct Request {
    pub opcode: c_int, pub source: *mut c_void, pub target_id: i32,
    pub target_offset: u64, pub length: u64,
}
#[repr(C)]
#[derive(Default)]
pub(super) struct Status { pub status: c_int, pub transferred_bytes: u64 }

pub(super) struct Library(*mut c_void);
// dlopen handles/function addresses can be shared; lifetime is owned by Api.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Drop for Library { fn drop(&mut self) { if !self.0.is_null() { unsafe { libc::dlclose(self.0); } } } }

macro_rules! api {
    ($($name:ident : $ty:ty => $symbol:literal),+ $(,)?) => {
        pub(super) struct Api { $(pub $name: $ty,)+ _library: Library }
        impl Api {
            pub fn load(path: &Path) -> Result<Self> {
                if !path.is_absolute() { return Err(DataFlowError::Invalid("native library path must be absolute".into())); }
                let path = CString::new(path.as_os_str().as_bytes()).map_err(|_| DataFlowError::Invalid("NUL in library path".into()))?;
                let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if handle.is_null() { return Err(DataFlowError::Transfer(format!("native library load: {}", dl_error()))); }
                let library = Library(handle);
                $(let $name: $ty = unsafe {
                    libc::dlerror();
                    let symbol = libc::dlsym(handle, concat!($symbol, "\0").as_ptr().cast());
                    if symbol.is_null() { return Err(DataFlowError::Transfer(format!("missing public C symbol {}: {}", $symbol, dl_error()))); }
                    std::mem::transmute::<*mut c_void, $ty>(symbol)
                };)+
                Ok(Self { $($name,)+ _library: library })
            }
        }
    }
}
fn dl_error() -> String {
    let error = unsafe { libc::dlerror() };
    if error.is_null() { "unknown loader error".into() }
    else { unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned() }
}
api! {
    completion_abi: unsafe extern "C" fn() -> u32 => "omniFlowCompletionABI",
    transport_abi: unsafe extern "C" fn() -> u32 => "omniFlowTransportABI",
    create: unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, u64, c_int) -> *mut c_void => "createTransferEngine",
    destroy: unsafe extern "C" fn(*mut c_void) -> () => "destroyTransferEngine",
    endpoint: unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int => "getLocalIpAndPort",
    install: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> *mut c_void => "installTransport",
    register: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, *const c_char, c_int) -> c_int => "registerLocalMemory",
    unregister: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int => "unregisterLocalMemory",
    open: unsafe extern "C" fn(*mut c_void, *const c_char) -> i32 => "openSegmentNoCache",
    allocate: unsafe extern "C" fn(*mut c_void, usize) -> u64 => "allocateBatchID",
    submit: unsafe extern "C" fn(*mut c_void, u64, *mut Request, usize) -> c_int => "submitTransfer",
    status: unsafe extern "C" fn(*mut c_void, u64, usize, *mut Status) -> c_int => "getTransferStatus",
    free: unsafe extern "C" fn(*mut c_void, u64) -> c_int => "freeBatchID",
}

impl Api {
    pub fn validate_contracts(&self) -> Result<()> {
        if unsafe { (self.completion_abi)() } != 1 {
            return Err(DataFlowError::Transfer("unsupported native completion ABI; build the pinned patched SDK".into()));
        }
        if unsafe { (self.transport_abi)() } != 1 {
            return Err(DataFlowError::Transfer("unsupported native transport ABI; build the pinned patched SDK".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod faults {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    #[derive(Clone, Copy)]
    pub enum Fault { None, Register, Submit, Query, Pending, PendingOnce, Short, Free, FreeDeferred, Unregister }
    pub struct Counters {
        pub fault: Fault, pub frees: AtomicUsize, pub unregisters: AtomicUsize, pub destroys: AtomicUsize,
        pub submits: AtomicUsize, pub queries: AtomicUsize,
        pub submitted_lengths: Mutex<Vec<u64>>,
    }
    unsafe fn state<'a>(handle: *mut c_void) -> &'a Arc<Counters> { &*handle.cast::<Arc<Counters>>() }
    unsafe extern "C" fn create(_: *const c_char, _: *const c_char, _: *const c_char, _: u64, _: c_int) -> *mut c_void { std::ptr::null_mut() }
    unsafe extern "C" fn completion_abi() -> u32 { 1 }
    unsafe extern "C" fn destroy(h: *mut c_void) { let s = Box::from_raw(h.cast::<Arc<Counters>>()); s.destroys.fetch_add(1, Ordering::SeqCst); }
    unsafe extern "C" fn endpoint(_: *mut c_void, _: *mut c_char, _: usize) -> c_int { -1 }
    unsafe extern "C" fn install(_: *mut c_void, _: *const c_char, _: *mut *mut c_void) -> *mut c_void { std::ptr::null_mut() }
    unsafe extern "C" fn register(h: *mut c_void, _: *mut c_void, _: usize, _: *const c_char, _: c_int) -> c_int { if matches!(state(h).fault, Fault::Register) { -1 } else { 0 } }
    unsafe extern "C" fn unregister(h: *mut c_void, _: *mut c_void) -> c_int { state(h).unregisters.fetch_add(1, Ordering::SeqCst); if matches!(state(h).fault, Fault::Unregister) { -1 } else { 0 } }
    unsafe extern "C" fn open(_: *mut c_void, _: *const c_char) -> i32 { 1 }
    unsafe extern "C" fn allocate(_: *mut c_void, _: usize) -> u64 { 1 }
    unsafe extern "C" fn submit(h: *mut c_void, _: u64, reqs: *mut Request, count: usize) -> c_int {
        state(h).submits.fetch_add(1, Ordering::SeqCst);
        if !reqs.is_null() && count > 0 {
            let slice = std::slice::from_raw_parts(reqs, count);
            *state(h).submitted_lengths.lock() = slice.iter().map(|r| r.length).collect();
        }
        if matches!(state(h).fault, Fault::Submit) { -1 } else { 0 }
    }
    unsafe extern "C" fn status(h: *mut c_void, _: u64, index: usize, out: *mut Status) -> c_int {
        let count = state(h).queries.fetch_add(1, Ordering::SeqCst);
        if matches!(state(h).fault, Fault::Query) { return -1; }
        (*out).status = if matches!(state(h).fault, Fault::Pending)
            || (matches!(state(h).fault, Fault::PendingOnce) && count == 0) { 1 } else { 4 };
        let expected = state(h).submitted_lengths.lock().get(index).copied().unwrap_or(8);
        (*out).transferred_bytes = if matches!(state(h).fault, Fault::Short) { expected.saturating_sub(1) } else { expected }; 0
    }
    unsafe extern "C" fn free(h: *mut c_void, _: u64) -> c_int {
        state(h).frees.fetch_add(1, Ordering::SeqCst);
        match state(h).fault {
            Fault::Free => -1,
            Fault::FreeDeferred => 5,
            _ => 0,
        }
    }
    pub fn api(fault: Fault) -> (Api, *mut c_void, Arc<Counters>) {
        let counters = Arc::new(Counters { fault, frees: AtomicUsize::new(0), unregisters: AtomicUsize::new(0),
            destroys: AtomicUsize::new(0), submits: AtomicUsize::new(0), queries: AtomicUsize::new(0),
            submitted_lengths: Mutex::new(Vec::new()) });
        let handle = Box::into_raw(Box::new(counters.clone())).cast();
        (Api { completion_abi, transport_abi: completion_abi, create, destroy, endpoint, install, register, unregister, open, allocate, submit, status, free,
            _library: Library(std::ptr::null_mut()) }, handle, counters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn public_abi_layout_on_supported_linux_platform() {
        assert_eq!(std::mem::size_of::<usize>(), 8);
        assert_eq!(std::mem::size_of::<Request>(), 40);
        assert_eq!(std::mem::offset_of!(Request, source), 8);
        assert_eq!(std::mem::offset_of!(Request, target_id), 16);
        assert_eq!(std::mem::offset_of!(Request, target_offset), 24);
        assert_eq!(std::mem::size_of::<Status>(), 16);
    }
    #[test]
    fn missing_sdk_is_an_error_not_a_transport_fallback() {
        assert!(Api::load(Path::new("relative.so")).is_err());
        assert!(Api::load(Path::new("/nonexistent/omni-transfer-engine.so")).is_err());
    }
    #[test]
    fn unsupported_native_contracts_are_rejected_before_engine_creation() {
        unsafe extern "C" fn disabled() -> u32 { 0 }
        unsafe extern "C" fn incompatible() -> u32 { 2 }
        for marker in [disabled as unsafe extern "C" fn() -> u32, incompatible] {
            let (mut api, handle, _) = faults::api(faults::Fault::None);
            assert!(api.validate_contracts().is_ok()); api.completion_abi = marker;
            assert!(api.validate_contracts().is_err());
            api.completion_abi = api.transport_abi;
            api.transport_abi = marker;
            assert!(api.validate_contracts().is_err());
            unsafe { (api.destroy)(handle); }
        }
    }
}
