//! Thread-local deterministic C ABI injection; no CUDA hardware is claimed.
use super::*;
use std::cell::RefCell;
#[derive(Default, Clone, Debug)]
pub(in crate::memory) struct Counts {
    pub device_allocations:usize, pub fail_device_allocate:bool,
    pub host_allocations: usize, pub stream_creates: usize,
    pub submits: usize, pub fences: usize, pub device_frees: usize,
    pub host_frees: usize, pub stream_frees: usize, pub releases: usize,
    pub fail_submit: Option<usize>, pub fail_fence: bool, pub fail_host: bool,
    pub callbacks:usize, pub fail_callback_register:bool, pub fail_callback_status:bool, pub callback_pending:bool,
    pub event_creates: usize, pub event_exports: usize, pub event_imports: usize, pub event_records: usize, pub event_queries: usize, pub event_frees: usize,
    pub stream_event_waits: usize, pub fail_stream_event_wait: bool,
    pub event_pending: bool, pub fail_event_create: bool, pub fail_event_record: bool,
    pub fail_event_query: bool, pub foreign_stream: bool,
    pub memory_imports:usize,pub memory_closes:usize,pub fail_memory_import:bool,pub fail_memory_close:bool,
    pub fail_event_import:bool, pub fail_event_free:bool,
}
thread_local! { static STATE: RefCell<Counts> = RefCell::default(); }
type DeferredCallback=(usize,unsafe extern "C" fn(Handle,c_int,Handle),usize,c_int);
thread_local! {static CALLBACK:RefCell<std::collections::VecDeque<DeferredCallback>>=RefCell::default();}
pub(in crate::memory) fn complete_callback() {
    let (stream,callback,data,status)=CALLBACK.with(|value|value.borrow_mut().pop_front()).expect("pending callback");
    unsafe {callback(stream as Handle,status,data as Handle);}
}
pub(in crate::memory) fn reset(fault: Counts) { STATE.with(|s| *s.borrow_mut() = fault); }
pub(in crate::memory) fn counts() -> Counts { STATE.with(|s| s.borrow().clone()) }
unsafe extern "C" fn init(_: c_uint) -> c_int { 0 }
unsafe extern "C" fn device(out: *mut c_int, ordinal: c_int) -> c_int { *out = ordinal; 0 }
unsafe extern "C" fn retain(out: *mut Handle, _: c_int) -> c_int { *out = 1usize as Handle; 0 }
unsafe extern "C" fn release(_: c_int) -> c_int { STATE.with(|s| s.borrow_mut().releases += 1); 0 }
unsafe extern "C" fn push(_: Handle) -> c_int { 0 }
unsafe extern "C" fn pop(out: *mut Handle) -> c_int { *out = 1usize as Handle; 0 }
unsafe extern "C" fn allocate(out: *mut u64, bytes: usize) -> c_int {
    if STATE.with(|s| {let mut s=s.borrow_mut(); if s.fail_device_allocate {true} else {s.device_allocations+=1;false}}) {return 2;} *out = libc::malloc(bytes) as u64; 0 }
unsafe extern "C" fn free(ptr: u64) -> c_int { STATE.with(|s| s.borrow_mut().device_frees += 1); libc::free(ptr as Handle); 0 }
unsafe extern "C" fn host_allocate(out: *mut Handle, bytes: usize, _: c_uint) -> c_int {
    STATE.with(|s|s.borrow_mut().host_allocations+=1);
    if STATE.with(|s| s.borrow().fail_host) { return 2; }
    *out = libc::malloc(bytes); 0
}
unsafe extern "C" fn host_free(ptr: Handle) -> c_int { STATE.with(|s| s.borrow_mut().host_frees += 1); libc::free(ptr); 0 }
unsafe extern "C" fn stream(out: *mut Handle, flags: c_uint) -> c_int { STATE.with(|s|s.borrow_mut().stream_creates+=1); assert_eq!(flags, 1); *out = 2usize as Handle; 0 }
unsafe extern "C" fn stream_free(_: Handle) -> c_int { STATE.with(|s| s.borrow_mut().stream_frees += 1); 0 }
unsafe extern "C" fn stream_callback(stream:Handle,callback:unsafe extern "C" fn(Handle,c_int,Handle),data:Handle,_flags:c_uint)->c_int {
    let (fail,status)=STATE.with(|s| {let mut s=s.borrow_mut();s.callbacks+=1;(s.fail_callback_register,if s.fail_callback_status {700}else{0})});
    if fail {return 700;}
    if STATE.with(|s|s.borrow().callback_pending) {
        CALLBACK.with(|value| {value.borrow_mut().push_back((stream as usize,callback,data as usize,status));});
    }else {callback(stream,status,data);}
    0
}
unsafe extern "C" fn synchronize(_: Handle) -> c_int {
    STATE.with(|s| { let mut s = s.borrow_mut(); s.fences += 1; if s.fail_fence { 700 } else { 0 } })
}
unsafe extern "C" fn context_synchronize()->c_int {synchronize(std::ptr::null_mut())}
unsafe extern "C" fn stream_context(_: Handle, out: *mut Handle) -> c_int {
    *out = STATE.with(|s| if s.borrow().foreign_stream { 99usize } else { 1usize }) as Handle; 0
}
unsafe extern "C" fn event_create(out: *mut Handle, flags: c_uint) -> c_int {
    STATE.with(|s|s.borrow_mut().event_creates+=1);
    assert!(flags == 6 || flags == 2);
    if STATE.with(|s| s.borrow().fail_event_create) { return 2; }
    *out = 3usize as Handle; 0
}
unsafe extern "C" fn event_record(_: Handle, _: Handle) -> c_int {
    STATE.with(|s| { let mut s = s.borrow_mut(); s.event_records += 1; if s.fail_event_record { 700 } else { 0 } })
}
unsafe extern "C" fn stream_wait_event(_:Handle,_:Handle,flags:c_uint)->c_int {
    assert_eq!(flags,0);
    STATE.with(|state|{let mut state=state.borrow_mut();state.stream_event_waits+=1;
        if state.fail_stream_event_wait {700}else{0}})
}
unsafe extern "C" fn event_query(_: Handle) -> c_int {
    STATE.with(|s| { let mut s = s.borrow_mut(); s.event_queries += 1;
        if s.fail_event_query { 700 } else if s.event_pending { 600 } else { 0 }
    })
}
unsafe extern "C" fn event_free(_: Handle) -> c_int { STATE.with(|s| {let mut s=s.borrow_mut();s.event_frees+=1;if s.fail_event_free {700} else {0}}) }
unsafe fn copy(target: Handle, source: *const c_void, bytes: usize) -> c_int {
    let fail = STATE.with(|s| { let mut s = s.borrow_mut(); s.submits += 1; s.fail_submit == Some(s.submits) });
    if fail { return 1; }
    std::ptr::copy_nonoverlapping(source.cast::<u8>(), target.cast::<u8>(), bytes); 0
}
unsafe extern "C" fn h2d(target: u64, source: *const c_void, bytes: usize, _: Handle) -> c_int { copy(target as Handle, source, bytes) }
unsafe extern "C" fn d2h(target: Handle, source: u64, bytes: usize, _: Handle) -> c_int { copy(target, source as *const c_void, bytes) }
unsafe extern "C" fn d2d(target: u64, source: u64, bytes: usize, _: Handle) -> c_int { copy(target as Handle, source as *const c_void, bytes) }
unsafe extern "C" fn peer(target: u64, _: Handle, source: u64, _: Handle, bytes: usize, _: Handle) -> c_int {
    copy(target as Handle, source as *const c_void, bytes)
}
pub(in crate::memory::backends::device) fn api() -> Api {
    Api { init, device, retain, release, push, pop, allocate, free, host_allocate, host_free,
        stream, stream_free, stream_callback, synchronize, context_synchronize,stream_context, event_create, event_record, stream_wait_event, event_query, event_free,
        uuid, memory_export, memory_import, memory_close, event_export, event_import,
        h2d, d2h, d2d, peer, event_rearm: None, host_register_override: None, _library: Library(std::ptr::null_mut()) }
}
unsafe extern "C" fn uuid(out: *mut Uuid, _: c_int) -> c_int { *out = Uuid {bytes:[0;16]}; 0 }
unsafe extern "C" fn memory_export(out: *mut IpcHandle, address: u64) -> c_int {
    *out = IpcHandle {bytes:[0;64]}; (&mut (*out).bytes)[..8].copy_from_slice(&address.to_ne_bytes()); 0
}
unsafe extern "C" fn memory_import(out: *mut u64, handle: IpcHandle, _: c_uint) -> c_int {
    if STATE.with(|s| {let mut s=s.borrow_mut();s.memory_imports+=1;s.fail_memory_import}) {return 208;}
    *out = u64::from_ne_bytes(handle.bytes[..8].try_into().unwrap()); 0
}
unsafe extern "C" fn memory_close(_: u64) -> c_int {
    STATE.with(|s| {let mut s=s.borrow_mut();s.memory_closes+=1;if s.fail_memory_close {700} else {0}})
}
unsafe extern "C" fn event_export(out: *mut IpcHandle, _: Handle) -> c_int {STATE.with(|state|state.borrow_mut().event_exports+=1);*out=IpcHandle {bytes:[0;64]};0}
unsafe extern "C" fn event_import(out: *mut Handle, _: IpcHandle) -> c_int {
    STATE.with(|s|s.borrow_mut().event_imports+=1);
    if STATE.with(|s|s.borrow().fail_event_import) {return 400;}
    *out=3usize as Handle;0
}
