//! Huawei Ascend NPU (CANN / ACL) backend for Data Flow V2.
//!
//! Dynamically loads `libascendcl.so` via `dlopen` with zero compile-time CANN
//! dependency and adapts ACL runtime/IPC/Notify/callback semantics onto the
//! shared `Device` / `WavePool` / `ImportedDevicePool` / `ImportedDeviceWrite`
//! invariants.
use super::abi::{Api, Handle, HostRegisterApi, IpcHandle, Library, Uuid};
use super::runtime::{DeviceCapabilities, DeviceIpcHandleKind, DeviceRuntime};
use super::{DeviceIpcDescriptor, DevicePoolDescriptor};
use crate::memory::DeviceKind;
use crate::types::{DataFlowError, Result};
use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::{atomic::{AtomicBool, AtomicUsize, Ordering}, OnceLock};

/// Canonical CANN runtime library loaded dynamically via `dlopen` once native
/// Ascend NPU device pools are enabled.
pub const ASCEND_ACL_LIBRARY: &str = "libascendcl.so";

/// Required ACL driver symbols mapped onto `DeviceRuntime` operations.
pub struct AscendAclSymbols;

impl AscendAclSymbols {
    pub const INIT: &'static str = "aclInit";
    pub const SET_DEVICE: &'static str = "aclrtSetDevice";
    pub const CREATE_CONTEXT: &'static str = "aclrtCreateContext";
    pub const DESTROY_CONTEXT: &'static str = "aclrtDestroyContext";
    pub const SET_CURRENT_CONTEXT: &'static str = "aclrtSetCurrentContext";
    pub const MALLOC: &'static str = "aclrtMalloc";
    pub const FREE: &'static str = "aclrtFree";
    pub const MALLOC_HOST: &'static str = "aclrtMallocHost";
    pub const FREE_HOST: &'static str = "aclrtFreeHost";
    pub const HOST_REGISTER: &'static str = "aclrtHostRegister";
    pub const HOST_UNREGISTER: &'static str = "aclrtHostUnregister";
    pub const CREATE_STREAM: &'static str = "aclrtCreateStreamWithConfig";
    pub const DESTROY_STREAM: &'static str = "aclrtDestroyStream";
    pub const SYNCHRONIZE_STREAM: &'static str = "aclrtSynchronizeStream";
    pub const LAUNCH_CALLBACK: &'static str = "aclrtLaunchCallback";
    pub const SUBSCRIBE_REPORT: &'static str = "aclrtSubscribeReport";
    pub const UNSUBSCRIBE_REPORT: &'static str = "aclrtUnSubscribeReport";
    pub const PROCESS_REPORT: &'static str = "aclrtProcessReport";
    pub const CREATE_EVENT: &'static str = "aclrtCreateEventWithFlag";
    pub const DESTROY_EVENT: &'static str = "aclrtDestroyEvent";
    pub const RECORD_EVENT: &'static str = "aclrtRecordEvent";
    pub const QUERY_EVENT_STATUS: &'static str = "aclrtQueryEventStatus";
    pub const STREAM_WAIT_EVENT: &'static str = "aclrtStreamWaitEvent";
    pub const MEMCPY_ASYNC: &'static str = "aclrtMemcpyAsync";
    pub const DEVICE_CAN_ACCESS_PEER: &'static str = "aclrtDeviceCanAccessPeer";
    pub const DEVICE_ENABLE_PEER_ACCESS: &'static str = "aclrtDeviceEnablePeerAccess";
    pub const MEM_RESERVE_ADDRESS: &'static str = "aclrtReserveMemAddress";
    pub const MEM_MALLOC_PHYSICAL: &'static str = "aclrtMallocPhysical";
    pub const MEM_MAP: &'static str = "aclrtMapMem";
    pub const MEM_UNMAP: &'static str = "aclrtUnmapMem";
    pub const MEM_EXPORT_SHAREABLE: &'static str = "aclrtMemExportToShareableHandle";
    pub const MEM_SET_PID_SHAREABLE: &'static str = "aclrtMemSetPidToShareableHandle";
    pub const MEM_IMPORT_SHAREABLE: &'static str = "aclrtMemImportFromShareableHandle";
}

const ACL_ERROR_REPEAT_INITIALIZE: c_int = 100002;
const ACL_ERROR_RT_FEATURE_NOT_SUPPORT: c_int = 207000;
const ACL_MEM_HANDLE_TYPE_NONE: c_uint = 0;
const ACL_MEM_ALLOCATION_TYPE_PINNED: c_uint = 0;
const ACL_HBM_MEM_HUGE: c_uint = 4;
const ACL_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
const ACL_RT_MEM_ACCESS_FLAGS_READWRITE: c_uint = 3;
const VMM_IPC_MAGIC: &[u8; 8] = b"OMNIVMM1";
const ACL_STREAM_FAST_FLAGS: c_uint = 3; // ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC
const ACL_EVENT_SYNC: c_uint = 1;
const ACL_EVENT_RECORDED_STATUS_COMPLETE: c_int = 1;
const ACL_CALLBACK_BLOCK: c_uint = 1;
const ACL_MEMCPY_HOST_TO_DEVICE: c_uint = 1;
const ACL_MEMCPY_DEVICE_TO_HOST: c_uint = 2;
const ACL_MEMCPY_DEVICE_TO_DEVICE: c_uint = 3;
const ACL_HOST_REGISTER_MAPPED: c_uint = 0;
const CUDA_ERROR_NOT_READY: c_int = 600;

static ACL_PROCESS_EXITING: AtomicBool = AtomicBool::new(false);
static ACL_REPORT_THREADS_ACTIVE: AtomicUsize = AtomicUsize::new(0);

extern "C" fn mark_acl_process_exiting() {
    ACL_PROCESS_EXITING.store(true, Ordering::Release);
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(100);
    while ACL_REPORT_THREADS_ACTIVE.load(Ordering::Acquire) > 0
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

#[repr(C)]
struct AclMemLocation {
    id: u32,
    location_type: c_uint,
}

#[repr(C)]
struct AclPhysicalMemProp {
    handle_type: c_uint,
    allocation_type: c_uint,
    mem_attr: c_uint,
    location: AclMemLocation,
    reserve: u64,
}

#[repr(C)]
struct AclMemAccessDesc {
    flags: c_uint,
    location: AclMemLocation,
    rsv: [u8; 12],
}

struct AclFns {
    _lib: Library,
    init: unsafe extern "C" fn(*const c_char) -> c_int,
    set_device: unsafe extern "C" fn(c_int) -> c_int,
    get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    create_context: unsafe extern "C" fn(*mut Handle, c_int) -> c_int,
    set_current_context: unsafe extern "C" fn(Handle) -> c_int,
    get_current_context: unsafe extern "C" fn(*mut Handle) -> c_int,
    malloc_physical: unsafe extern "C" fn(*mut Handle, usize, *const AclPhysicalMemProp, u64) -> c_int,
    free_physical: unsafe extern "C" fn(Handle) -> c_int,
    reserve_mem_address: unsafe extern "C" fn(*mut Handle, usize, usize, Handle, u64) -> c_int,
    release_mem_address: unsafe extern "C" fn(Handle) -> c_int,
    map_mem: unsafe extern "C" fn(Handle, usize, usize, Handle, u64) -> c_int,
    unmap_mem: unsafe extern "C" fn(Handle) -> c_int,
    mem_set_access: Option<unsafe extern "C" fn(Handle, usize, *const AclMemAccessDesc, usize) -> c_int>,
    malloc_host: unsafe extern "C" fn(*mut Handle, usize) -> c_int,
    free_host: unsafe extern "C" fn(Handle) -> c_int,
    host_register: Option<unsafe extern "C" fn(Handle, u64, c_uint, *mut Handle) -> c_int>,
    host_unregister: Option<unsafe extern "C" fn(Handle) -> c_int>,
    create_stream: unsafe extern "C" fn(*mut Handle, c_uint, c_uint) -> c_int,
    destroy_stream: unsafe extern "C" fn(Handle) -> c_int,
    sync_stream: unsafe extern "C" fn(Handle) -> c_int,
    sync_device: unsafe extern "C" fn() -> c_int,
    subscribe_report: unsafe extern "C" fn(u64, Handle) -> c_int,
    unsubscribe_report: unsafe extern "C" fn(u64, Handle) -> c_int,
    launch_callback: unsafe extern "C" fn(unsafe extern "C" fn(*mut c_void), *mut c_void, c_uint, Handle) -> c_int,
    process_report: unsafe extern "C" fn(c_int) -> c_int,
    create_event: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    destroy_event: unsafe extern "C" fn(Handle) -> c_int,
    record_event: unsafe extern "C" fn(Handle, Handle) -> c_int,
    stream_wait_event: unsafe extern "C" fn(Handle, Handle) -> c_int,
    query_event_status: unsafe extern "C" fn(Handle, *mut c_int) -> c_int,
    memcpy_async: unsafe extern "C" fn(Handle, usize, *const c_void, usize, c_uint, Handle) -> c_int,
    can_access_peer: Option<unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int>,
    enable_peer_access: Option<unsafe extern "C" fn(c_int, c_uint) -> c_int>,
    get_uuid: Option<unsafe extern "C" fn(c_int, *mut Uuid) -> c_int>,
    get_bare_tgid: Option<unsafe extern "C" fn(*mut c_uint) -> c_int>,
    mem_export_shareable: unsafe extern "C" fn(Handle, c_uint, u64, *mut u64) -> c_int,
    mem_set_pid_shareable: unsafe extern "C" fn(u64, *mut c_int, usize) -> c_int,
    mem_import_shareable: unsafe extern "C" fn(u64, c_int, *mut Handle) -> c_int,
    create_notify: unsafe extern "C" fn(*mut Handle, u64) -> c_int,
    destroy_notify: unsafe extern "C" fn(Handle) -> c_int,
    record_notify: unsafe extern "C" fn(Handle, Handle) -> c_int,
    wait_reset_notify: unsafe extern "C" fn(Handle, Handle, c_uint) -> c_int,
    notify_export_key: unsafe extern "C" fn(Handle, *mut c_char, usize, u64) -> c_int,
    notify_set_import_pid: unsafe extern "C" fn(Handle, *mut c_int, usize) -> c_int,
    notify_import_by_key: unsafe extern "C" fn(*mut Handle, *const c_char, u64) -> c_int,
}
unsafe impl Send for AclFns {}
unsafe impl Sync for AclFns {}

fn dl_error() -> String {
    let err = unsafe { libc::dlerror() };
    if err.is_null() { "unknown dlopen error".into() }
    else { unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned() }
}

unsafe fn load_sym<T>(handle: Handle, name: &'static [u8]) -> Result<T> {
    let sym = libc::dlsym(handle, name.as_ptr().cast());
    if sym.is_null() {
        let label = CStr::from_bytes_with_nul(name).map(|s| s.to_string_lossy()).unwrap_or_default();
        return Err(DataFlowError::Transfer(format!("missing Ascend ACL symbol {label}")));
    }
    Ok(std::mem::transmute_copy::<Handle, T>(&sym))
}

unsafe fn load_opt_sym<T>(handle: Handle, name: &'static [u8]) -> Option<T> {
    let sym = libc::dlsym(handle, name.as_ptr().cast());
    if sym.is_null() { None } else { Some(std::mem::transmute_copy::<Handle, T>(&sym)) }
}

fn acl_fns() -> Result<&'static AclFns> {
    static ACL: OnceLock<std::result::Result<AclFns, String>> = OnceLock::new();
    let loaded = ACL.get_or_init(|| unsafe {
        let lib_name = CString::new(ASCEND_ACL_LIBRARY).map_err(|e| e.to_string())?;
        let handle = libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if handle.is_null() {
            return Err(format!("Ascend ACL driver load ({ASCEND_ACL_LIBRARY}): {}", dl_error()));
        }
        let build = (|| -> Result<AclFns> {
            Ok(AclFns {
                _lib: Library(handle),
                init: load_sym(handle, b"aclInit\0")?,
                set_device: load_sym(handle, b"aclrtSetDevice\0")?,
                get_device: load_sym(handle, b"aclrtGetDevice\0")?,
                create_context: load_sym(handle, b"aclrtCreateContext\0")?,
                set_current_context: load_sym(handle, b"aclrtSetCurrentContext\0")?,
                get_current_context: load_sym(handle, b"aclrtGetCurrentContext\0")?,
                malloc_physical: load_sym(handle, b"aclrtMallocPhysical\0")?,
                free_physical: load_sym(handle, b"aclrtFreePhysical\0")?,
                reserve_mem_address: load_sym(handle, b"aclrtReserveMemAddress\0")?,
                release_mem_address: load_sym(handle, b"aclrtReleaseMemAddress\0")?,
                map_mem: load_sym(handle, b"aclrtMapMem\0")?,
                unmap_mem: load_sym(handle, b"aclrtUnmapMem\0")?,
                mem_set_access: load_opt_sym(handle, b"aclrtMemSetAccess\0"),
                malloc_host: load_sym(handle, b"aclrtMallocHost\0")?,
                free_host: load_sym(handle, b"aclrtFreeHost\0")?,
                host_register: load_opt_sym(handle, b"aclrtHostRegister\0"),
                host_unregister: load_opt_sym(handle, b"aclrtHostUnregister\0"),
                create_stream: load_sym(handle, b"aclrtCreateStreamWithConfig\0")?,
                destroy_stream: load_sym(handle, b"aclrtDestroyStream\0")?,
                sync_stream: load_sym(handle, b"aclrtSynchronizeStream\0")?,
                sync_device: load_sym(handle, b"aclrtSynchronizeDevice\0")?,
                subscribe_report: load_sym(handle, b"aclrtSubscribeReport\0")?,
                unsubscribe_report: load_sym(handle, b"aclrtUnSubscribeReport\0")?,
                launch_callback: load_sym(handle, b"aclrtLaunchCallback\0")?,
                process_report: load_sym(handle, b"aclrtProcessReport\0")?,
                create_event: load_sym(handle, b"aclrtCreateEventWithFlag\0")?,
                destroy_event: load_sym(handle, b"aclrtDestroyEvent\0")?,
                record_event: load_sym(handle, b"aclrtRecordEvent\0")?,
                stream_wait_event: load_sym(handle, b"aclrtStreamWaitEvent\0")?,
                query_event_status: load_sym(handle, b"aclrtQueryEventStatus\0")?,
                memcpy_async: load_sym(handle, b"aclrtMemcpyAsync\0")?,
                can_access_peer: load_opt_sym(handle, b"aclrtDeviceCanAccessPeer\0"),
                enable_peer_access: load_opt_sym(handle, b"aclrtDeviceEnablePeerAccess\0"),
                get_uuid: load_opt_sym(handle, b"aclrtDeviceGetUuid\0"),
                get_bare_tgid: load_opt_sym(handle, b"aclrtDeviceGetBareTgid\0"),
                mem_export_shareable: load_sym(handle, b"aclrtMemExportToShareableHandle\0")?,
                mem_set_pid_shareable: load_sym(handle, b"aclrtMemSetPidToShareableHandle\0")?,
                mem_import_shareable: load_sym(handle, b"aclrtMemImportFromShareableHandle\0")?,
                create_notify: load_sym(handle, b"aclrtCreateNotify\0")?,
                destroy_notify: load_sym(handle, b"aclrtDestroyNotify\0")?,
                record_notify: load_sym(handle, b"aclrtRecordNotify\0")?,
                wait_reset_notify: load_sym(handle, b"aclrtWaitAndResetNotify\0")?,
                notify_export_key: load_sym(handle, b"aclrtNotifyGetExportKey\0")?,
                notify_set_import_pid: load_sym(handle, b"aclrtNotifySetImportPid\0")?,
                notify_import_by_key: load_sym(handle, b"aclrtNotifyImportByKey\0")?,
            })
        })();
        match build {
            Ok(fns) => {
                let _ = libc::atexit(mark_acl_process_exiting);
                Ok(fns)
            }
            Err(err) => { libc::dlclose(handle); Err(err.to_string()) }
        }
    });
    loaded.as_ref().map_err(|msg| DataFlowError::Transfer(msg.clone()))
}

#[derive(Clone, Copy)]
struct HelperLane { stream: usize, event: usize }

#[derive(Clone, Copy)]
struct VmmAlloc {
    phy: usize,
    bytes: usize,
    ctx: usize,
}

#[derive(Clone, Copy)]
struct ExportedVmm {
    addr: u64,
    ctx: usize,
}

struct AclState {
    primary_contexts: Mutex<HashMap<c_int, usize>>,
    context_devices: Mutex<HashMap<usize, c_int>>,
    allocs: Mutex<std::collections::BTreeMap<u64, VmmAlloc>>,
    peer_vmm_access: Mutex<HashSet<(u64, c_int)>>,
    exported_mem_by_addr: Mutex<HashMap<u64, (u64, [u8; 64])>>,
    exported_vmm: Mutex<HashMap<u64, ExportedVmm>>,
    authorized_vmm_peers: Mutex<HashSet<(u64, i32)>>,
    imported_vmm: Mutex<HashMap<u64, usize>>,
    exported_notifies: Mutex<HashMap<String, (usize, usize)>>,
    authorized_notify_peers: Mutex<HashSet<(String, i32)>>,
    report_threads: Mutex<HashMap<usize, u64>>,
    subscribed_streams: Mutex<HashMap<usize, u64>>,
    helper_lanes: Mutex<HashMap<usize, Vec<HelperLane>>>,
    wait_streams: Mutex<HashMap<usize, Vec<usize>>>,
    peer_enabled: Mutex<HashSet<(c_int, c_int)>>,
    peer_enabled_mask: [std::sync::atomic::AtomicU64; 64],
}

fn acl_state() -> &'static AclState {
    static STATE: OnceLock<AclState> = OnceLock::new();
    STATE.get_or_init(|| AclState {
        primary_contexts: Mutex::new(HashMap::new()),
        context_devices: Mutex::new(HashMap::new()),
        allocs: Mutex::new(std::collections::BTreeMap::new()),
        peer_vmm_access: Mutex::new(HashSet::new()),
        exported_mem_by_addr: Mutex::new(HashMap::new()),
        exported_vmm: Mutex::new(HashMap::new()),
        authorized_vmm_peers: Mutex::new(HashSet::new()),
        imported_vmm: Mutex::new(HashMap::new()),
        exported_notifies: Mutex::new(HashMap::new()),
        authorized_notify_peers: Mutex::new(HashSet::new()),
        report_threads: Mutex::new(HashMap::new()),
        subscribed_streams: Mutex::new(HashMap::new()),
        helper_lanes: Mutex::new(HashMap::new()),
        wait_streams: Mutex::new(HashMap::new()),
        peer_enabled: Mutex::new(HashSet::new()),
        peer_enabled_mask: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
    })
}

thread_local! {
    static ACL_CTX_STACK: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

fn report_thread_id_for_context(ctx: Handle) -> u64 {
    let ctx_key = ctx as usize;
    let mut threads = acl_state().report_threads.lock();
    if let Some(&tid) = threads.get(&ctx_key) {
        return tid;
    }
    let (tx, rx) = std::sync::mpsc::sync_channel::<u64>(1);
    std::thread::Builder::new()
        .name(format!("omni-acl-report-{ctx_key:x}"))
        .spawn(move || {
            struct ActiveGuard;
            impl Drop for ActiveGuard {
                fn drop(&mut self) {
                    ACL_REPORT_THREADS_ACTIVE.fetch_sub(1, Ordering::Release);
                }
            }
            ACL_REPORT_THREADS_ACTIVE.fetch_add(1, Ordering::AcqRel);
            let _guard = ActiveGuard;
            if let Ok(acl) = acl_fns() {
                if ctx_key != 0 {
                    let _ = unsafe { (acl.set_current_context)(ctx_key as Handle) };
                }
                let tid = unsafe { libc::pthread_self() as u64 };
                let _ = tx.send(tid);
                while !ACL_PROCESS_EXITING.load(Ordering::Acquire) {
                    let _ = unsafe { (acl.process_report)(20) };
                }
            }
        })
        .expect("spawn Ascend ACL report thread");
    let tid = rx.recv().unwrap_or(0);
    threads.insert(ctx_key, tid);
    tid
}

struct NpuEvent {
    local_event: Handle,
    ctx: Handle,
    notify: Mutex<NpuNotifyState>,
}

enum NpuNotifyState {
    Local,
    Exported {
        notify: Handle,
        key: String,
        wait_stream: Option<Handle>,
        wait_enqueued: bool,
    },
    Imported {
        notify: Handle,
    },
}

struct DirectCallback {
    cb: unsafe extern "C" fn(Handle, c_int, Handle),
    stream: Handle,
    data: Handle,
}

struct ForeignCallback {
    cb: unsafe extern "C" fn(Handle, c_int, Handle),
    stream: Handle,
    data: Handle,
    ctx: usize,
    lane: HelperLane,
}

unsafe extern "C" fn direct_callback_trampoline(raw: *mut c_void) {
    let boxed = Box::from_raw(raw.cast::<DirectCallback>());
    (boxed.cb)(boxed.stream, 0, boxed.data);
}

unsafe extern "C" fn foreign_callback_trampoline(raw: *mut c_void) {
    let boxed = Box::from_raw(raw.cast::<ForeignCallback>());
    acl_state()
        .helper_lanes
        .lock()
        .entry(boxed.ctx)
        .or_default()
        .push(boxed.lane);
    (boxed.cb)(boxed.stream, 0, boxed.data);
}

fn handle_key_str(bytes: &[u8]) -> Result<CString> {
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    if len == 0 {
        return Err(DataFlowError::Invalid("empty Ascend IPC key".into()));
    }
    CString::new(&bytes[..len]).map_err(|_| DataFlowError::Invalid("invalid Ascend IPC key".into()))
}

fn resolve_physical_npu_ordinal(logical: c_int) -> c_int {
    for var in ["ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"] {
        if let Ok(raw) = std::env::var(var) {
            let ids: Vec<c_int> = raw
                .split(',')
                .filter_map(|part| part.trim().parse::<c_int>().ok())
                .collect();
            if let Ok(idx) = usize::try_from(logical) {
                if let Some(&phys) = ids.get(idx) {
                    return phys;
                }
            }
        }
    }
    logical
}

fn deterministic_npu_uuid(logical: c_int) -> [u8; 16] {
    static BOOT_ID: OnceLock<String> = OnceLock::new();
    let boot = BOOT_ID.get_or_init(|| {
        std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
            .unwrap_or_else(|_| "omni-ascend-host".into())
    });
    let phys = resolve_physical_npu_ordinal(logical);
    let mut hash_a: u64 = 0xcbf2_9ce4_8422_2325;
    let mut hash_b: u64 = 0x8422_2325_cbf2_9ce4;
    for &byte in boot.trim().as_bytes() {
        hash_a ^= u64::from(byte);
        hash_a = hash_a.wrapping_mul(0x0100_0000_01b3);
        hash_b = hash_b.wrapping_mul(0x0100_0000_01b3) ^ u64::from(byte);
    }
    for byte in phys.to_le_bytes() {
        hash_a ^= u64::from(byte);
        hash_a = hash_a.wrapping_mul(0x0100_0000_01b3);
        hash_b ^= u64::from(byte).wrapping_add(0x5a);
        hash_b = hash_b.wrapping_mul(0x0100_0000_01b3);
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&hash_a.to_le_bytes());
    out[8..].copy_from_slice(&hash_b.to_le_bytes());
    out
}

unsafe extern "C" fn shim_init(_flags: c_uint) -> c_int {
    static INIT_RC: OnceLock<c_int> = OnceLock::new();
    *INIT_RC.get_or_init(|| match acl_fns() {
        Ok(acl) => {
            let rc = (acl.init)(std::ptr::null());
            if rc == 0 || rc == ACL_ERROR_REPEAT_INITIALIZE { 0 } else { rc }
        }
        Err(_) => -1,
    })
}

unsafe extern "C" fn shim_device(out_dev: *mut c_int, ordinal: c_int) -> c_int {
    if out_dev.is_null() || ordinal < 0 { return -1; }
    *out_dev = ordinal;
    0
}

unsafe extern "C" fn shim_retain(out_ctx: *mut Handle, device: c_int) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let mut contexts = acl_state().primary_contexts.lock();
    if let Some(&ctx) = contexts.get(&device) {
        *out_ctx = ctx as Handle;
        return 0;
    }
    let rc = (acl.set_device)(device);
    if rc != 0 { return rc; }
    let mut ctx: Handle = std::ptr::null_mut();
    let got = (acl.get_current_context)(&mut ctx);
    if got != 0 || ctx.is_null() {
        let created = (acl.create_context)(&mut ctx, device);
        if created != 0 { return created; }
    }
    contexts.insert(device, ctx as usize);
    acl_state().context_devices.lock().insert(ctx as usize, device);
    *out_ctx = ctx;
    0
}

unsafe extern "C" fn shim_release(_device: c_int) -> c_int { 0 }

unsafe extern "C" fn shim_push(ctx: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let mut prev: Handle = std::ptr::null_mut();
    let _ = (acl.get_current_context)(&mut prev);
    let rc = (acl.set_current_context)(ctx);
    if rc == 0 {
        ACL_CTX_STACK.with(|stack| stack.borrow_mut().push((ctx as usize, prev as usize)));
    }
    rc
}

unsafe extern "C" fn shim_pop(out_ctx: *mut Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let Some((popped, prev)) = ACL_CTX_STACK.with(|stack| stack.borrow_mut().pop()) else {
        if !out_ctx.is_null() { *out_ctx = std::ptr::null_mut(); }
        return -1;
    };
    if !out_ctx.is_null() { *out_ctx = popped as Handle; }
    if prev != 0 { (acl.set_current_context)(prev as Handle) } else { 0 }
}

unsafe extern "C" fn shim_allocate(out_addr: *mut u64, bytes: usize) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    const CANN_TAIL_PADDING: usize = 512;
    const VMM_HUGE_ALIGN: usize = 2 * 1024 * 1024;
    let padded = bytes.max(1).saturating_add(CANN_TAIL_PADDING);
    let alloc_bytes = padded
        .checked_add(VMM_HUGE_ALIGN - 1)
        .map(|v| v & !(VMM_HUGE_ALIGN - 1))
        .unwrap_or(padded);
    let mut dev_id: c_int = 0;
    let dev_rc = (acl.get_device)(&mut dev_id);
    if dev_rc != 0 { return dev_rc; }
    let prop = AclPhysicalMemProp {
        handle_type: ACL_MEM_HANDLE_TYPE_NONE,
        allocation_type: ACL_MEM_ALLOCATION_TYPE_PINNED,
        mem_attr: ACL_HBM_MEM_HUGE,
        location: AclMemLocation {
            id: dev_id as u32,
            location_type: ACL_MEM_LOCATION_TYPE_DEVICE,
        },
        reserve: 0,
    };
    let mut phy: Handle = std::ptr::null_mut();
    let rc = (acl.malloc_physical)(&mut phy, alloc_bytes, &prop, 0);
    if rc != 0 { return rc; }
    let mut ptr: Handle = std::ptr::null_mut();
    let res_rc = (acl.reserve_mem_address)(&mut ptr, alloc_bytes, 0, std::ptr::null_mut(), 0);
    if res_rc != 0 {
        let _ = (acl.free_physical)(phy);
        return res_rc;
    }
    let map_rc = (acl.map_mem)(ptr, alloc_bytes, 0, phy, 0);
    if map_rc != 0 {
        let _ = (acl.release_mem_address)(ptr);
        let _ = (acl.free_physical)(phy);
        return map_rc;
    }
    let mut ctx: Handle = std::ptr::null_mut();
    let _ = (acl.get_current_context)(&mut ctx);
    let addr = ptr as usize as u64;
    acl_state().allocs.lock().insert(addr, VmmAlloc {
        phy: phy as usize,
        bytes: alloc_bytes,
        ctx: ctx as usize,
    });
    *out_addr = addr;
    0
}

unsafe extern "C" fn shim_free(addr: u64) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let alloc = acl_state().allocs.lock().remove(&addr);
    acl_state().peer_vmm_access.lock().retain(|&(base, _)| base != addr);
    if let Some((shareable, _)) = acl_state().exported_mem_by_addr.lock().remove(&addr) {
        acl_state().exported_vmm.lock().remove(&shareable);
        acl_state().authorized_vmm_peers.lock().retain(|&(handle, _)| handle != shareable);
    }
    let Some(alloc) = alloc else { return 0; };
    let ptr = addr as usize as Handle;
    let mut rc = (acl.unmap_mem)(ptr);
    let r_rel = (acl.release_mem_address)(ptr);
    if rc == 0 && r_rel != 0 { rc = r_rel; }
    let r_free = (acl.free_physical)(alloc.phy as Handle);
    if rc == 0 && r_free != 0 { rc = r_free; }
    rc
}

unsafe extern "C" fn shim_host_allocate(out_ptr: *mut Handle, bytes: usize, _flags: c_uint) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    (acl.malloc_host)(out_ptr, bytes)
}

unsafe extern "C" fn shim_host_free(ptr: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    (acl.free_host)(ptr)
}

unsafe extern "C" fn shim_stream(out_stream: *mut Handle, _flags: c_uint) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let mut ctx: Handle = std::ptr::null_mut();
    let _ = (acl.get_current_context)(&mut ctx);
    let mut stream: Handle = std::ptr::null_mut();
    let rc = (acl.create_stream)(&mut stream, 0, ACL_STREAM_FAST_FLAGS);
    if rc != 0 { return rc; }
    let tid = report_thread_id_for_context(ctx);
    let sub = (acl.subscribe_report)(tid, stream);
    if sub != 0 {
        let _ = (acl.destroy_stream)(stream);
        return sub;
    }
    acl_state().subscribed_streams.lock().insert(stream as usize, tid);
    *out_stream = stream;
    0
}

unsafe extern "C" fn shim_stream_free(stream: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    if let Some(tid) = acl_state().subscribed_streams.lock().remove(&(stream as usize)) {
        let _ = (acl.unsubscribe_report)(tid, stream);
    }
    (acl.destroy_stream)(stream)
}

unsafe extern "C" fn shim_stream_callback(
    stream: Handle,
    cb: unsafe extern "C" fn(Handle, c_int, Handle),
    data: Handle,
    _flags: c_uint,
) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let is_subscribed = !stream.is_null() && acl_state().subscribed_streams.lock().contains_key(&(stream as usize));
    if is_subscribed {
        let payload = Box::into_raw(Box::new(DirectCallback { cb, stream, data }));
        let rc = (acl.launch_callback)(direct_callback_trampoline, payload.cast(), ACL_CALLBACK_BLOCK, stream);
        if rc != 0 {
            drop(Box::from_raw(payload));
        }
        return rc;
    }
    let mut ctx: Handle = std::ptr::null_mut();
    let _ = (acl.get_current_context)(&mut ctx);
    let ctx_key = ctx as usize;
    let lane = if let Some(existing) = acl_state().helper_lanes.lock().get_mut(&ctx_key).and_then(Vec::pop) {
        existing
    } else {
        let mut helper_stream: Handle = std::ptr::null_mut();
        let rc = shim_stream(&mut helper_stream, 0);
        if rc != 0 { return rc; }
        let mut helper_event: Handle = std::ptr::null_mut();
        let ev_rc = (acl.create_event)(&mut helper_event, ACL_EVENT_SYNC);
        if ev_rc != 0 {
            let _ = shim_stream_free(helper_stream);
            return ev_rc;
        }
        HelperLane { stream: helper_stream as usize, event: helper_event as usize }
    };
    let rec = (acl.record_event)(lane.event as Handle, stream);
    if rec != 0 {
        acl_state().helper_lanes.lock().entry(ctx_key).or_default().push(lane);
        return rec;
    }
    let wait = (acl.stream_wait_event)(lane.stream as Handle, lane.event as Handle);
    if wait != 0 {
        acl_state().helper_lanes.lock().entry(ctx_key).or_default().push(lane);
        return wait;
    }
    let payload = Box::into_raw(Box::new(ForeignCallback { cb, stream, data, ctx: ctx_key, lane }));
    let rc = (acl.launch_callback)(foreign_callback_trampoline, payload.cast(), ACL_CALLBACK_BLOCK, lane.stream as Handle);
    if rc != 0 {
        let boxed = Box::from_raw(payload);
        acl_state().helper_lanes.lock().entry(ctx_key).or_default().push(boxed.lane);
    }
    rc
}

unsafe extern "C" fn shim_synchronize(stream: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    (acl.sync_stream)(stream)
}

unsafe extern "C" fn shim_context_synchronize() -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    (acl.sync_device)()
}

unsafe extern "C" fn shim_stream_context(_stream: Handle, out_ctx: *mut Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    (acl.get_current_context)(out_ctx)
}

unsafe extern "C" fn shim_event_create(out_event: *mut Handle, _flags: c_uint) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let mut local_event: Handle = std::ptr::null_mut();
    let rc = (acl.create_event)(&mut local_event, ACL_EVENT_SYNC);
    if rc != 0 { return rc; }
    let mut ctx: Handle = std::ptr::null_mut();
    let _ = (acl.get_current_context)(&mut ctx);
    let boxed = Box::into_raw(Box::new(NpuEvent {
        local_event,
        ctx,
        notify: Mutex::new(NpuNotifyState::Local),
    }));
    *out_event = boxed.cast();
    0
}

unsafe extern "C" fn shim_event_record(event: Handle, stream: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    if event.is_null() { return -1; }
    let ev = &*(event.cast::<NpuEvent>());
    let guard = ev.notify.lock();
    match *guard {
        NpuNotifyState::Imported { notify } => {
            let rc = (acl.record_notify)(notify, stream);
            if rc != 0 { return rc; }
            (acl.record_event)(ev.local_event, stream)
        }
        _ => (acl.record_event)(ev.local_event, stream),
    }
}

unsafe extern "C" fn shim_stream_wait_event(stream: Handle, event: Handle, _flags: c_uint) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    if event.is_null() { return -1; }
    let ev = &*(event.cast::<NpuEvent>());
    (acl.stream_wait_event)(stream, ev.local_event)
}

unsafe extern "C" fn shim_event_query(event: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    if event.is_null() { return -1; }
    let ev = &*(event.cast::<NpuEvent>());
    {
        let mut guard = ev.notify.lock();
        if let NpuNotifyState::Exported { notify, wait_stream, wait_enqueued, .. } = &mut *guard {
            if !*wait_enqueued {
                let ws = if let Some(s) = *wait_stream {
                    s
                } else if let Some(pooled) = acl_state().wait_streams.lock().get_mut(&(ev.ctx as usize)).and_then(Vec::pop) {
                    let s = pooled as Handle;
                    *wait_stream = Some(s);
                    s
                } else {
                    let mut s: Handle = std::ptr::null_mut();
                    let rc = (acl.create_stream)(&mut s, 0, ACL_STREAM_FAST_FLAGS);
                    if rc != 0 { return rc; }
                    *wait_stream = Some(s);
                    s
                };
                let wr = (acl.wait_reset_notify)(*notify, ws, 300_000);
                if wr != 0 { return wr; }
                let rec = (acl.record_event)(ev.local_event, ws);
                if rec != 0 { return rec; }
                *wait_enqueued = true;
            }
        }
    }
    let mut status: c_int = 0;
    let rc = (acl.query_event_status)(ev.local_event, &mut status);
    if rc != 0 { return rc; }
    if status == ACL_EVENT_RECORDED_STATUS_COMPLETE { 0 } else { CUDA_ERROR_NOT_READY }
}

unsafe extern "C" fn shim_event_rearm(event: Handle) -> c_int {
    if event.is_null() {
        return -1;
    }
    let npu_event = &*(event.cast::<NpuEvent>());
    let mut guard = npu_event.notify.lock();
    match &mut *guard {
        NpuNotifyState::Exported { wait_stream, wait_enqueued, .. } => {
            if let Some(stream_handle) = wait_stream.take() {
                acl_state()
                    .wait_streams
                    .lock()
                    .entry(npu_event.ctx as usize)
                    .or_default()
                    .push(stream_handle as usize);
            }
            *wait_enqueued = false;
            0
        }
        NpuNotifyState::Local => 0,
        NpuNotifyState::Imported { .. } => -1,
    }
}

unsafe extern "C" fn shim_event_free(event: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    if event.is_null() { return 0; }
    let boxed = Box::from_raw(event.cast::<NpuEvent>());
    let mut rc = 0;
    match boxed.notify.into_inner() {
        NpuNotifyState::Local => {}
        NpuNotifyState::Exported { notify, key, wait_stream, wait_enqueued } => {
            acl_state().exported_notifies.lock().remove(&key);
            acl_state().authorized_notify_peers.lock().retain(|(notify_key, _)| notify_key != &key);
            if let Some(ws) = wait_stream {
                let mut reusable = !wait_enqueued;
                if wait_enqueued && !boxed.local_event.is_null() {
                    let mut status: c_int = 0;
                    if (acl.query_event_status)(boxed.local_event, &mut status) == 0
                        && status == ACL_EVENT_RECORDED_STATUS_COMPLETE
                    {
                        reusable = true;
                    }
                }
                if reusable {
                    acl_state().wait_streams.lock().entry(boxed.ctx as usize).or_default().push(ws as usize);
                } else {
                    let _ = (acl.destroy_stream)(ws);
                }
            }
            let r = (acl.destroy_notify)(notify);
            if r != 0 { rc = r; }
        }
        NpuNotifyState::Imported { notify } => {
            let r = (acl.destroy_notify)(notify);
            if r != 0 { rc = r; }
        }
    }
    if !boxed.local_event.is_null() {
        let r = (acl.destroy_event)(boxed.local_event);
        if r != 0 { rc = r; }
    }
    rc
}

unsafe extern "C" fn shim_uuid(out_uuid: *mut Uuid, device: c_int) -> c_int {
    if out_uuid.is_null() { return -1; }
    if let Ok(acl) = acl_fns() {
        if let Some(get_uuid) = acl.get_uuid {
            let mut tmp = Uuid { bytes: [0; 16] };
            if get_uuid(device, &mut tmp) == 0 && tmp.bytes.iter().any(|&b| b != 0) {
                *out_uuid = tmp;
                return 0;
            }
        }
    }
    (*out_uuid).bytes = deterministic_npu_uuid(device);
    0
}

fn encode_vmm_ipc_handle(shareable: u64, alloc_bytes: usize) -> [u8; 64] {
    let mut buf = [0u8; 64];
    buf[0..8].copy_from_slice(VMM_IPC_MAGIC);
    buf[8..16].copy_from_slice(&shareable.to_le_bytes());
    buf[16..24].copy_from_slice(&(alloc_bytes as u64).to_le_bytes());
    buf
}

fn decode_vmm_ipc_handle(raw: &[u8]) -> Result<(u64, usize)> {
    if raw.len() < 24 || &raw[0..8] != VMM_IPC_MAGIC {
        return Err(DataFlowError::Invalid("invalid Ascend VMM IPC handle".into()));
    }
    let shareable = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    let bytes = u64::from_le_bytes(raw[16..24].try_into().unwrap());
    let alloc_bytes = usize::try_from(bytes)
        .map_err(|_| DataFlowError::Invalid("Ascend VMM IPC size overflow".into()))?;
    if alloc_bytes == 0 {
        return Err(DataFlowError::Invalid("empty Ascend VMM IPC handle".into()));
    }
    Ok((shareable, alloc_bytes))
}

unsafe extern "C" fn shim_memory_export(out_handle: *mut IpcHandle, addr: u64) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    if let Some(&(_, cached)) = acl_state().exported_mem_by_addr.lock().get(&addr) {
        (*out_handle).bytes = cached;
        return 0;
    }
    let Some(alloc) = acl_state().allocs.lock().get(&addr).copied() else {
        return -1;
    };
    let mut shareable: u64 = 0;
    let rc = (acl.mem_export_shareable)(alloc.phy as Handle, ACL_MEM_HANDLE_TYPE_NONE, 0, &mut shareable);
    if rc != 0 { return rc; }
    let buf = encode_vmm_ipc_handle(shareable, alloc.bytes);
    acl_state().exported_vmm.lock().insert(shareable, ExportedVmm { addr, ctx: alloc.ctx });
    acl_state().exported_mem_by_addr.lock().insert(addr, (shareable, buf));
    (*out_handle).bytes = buf;
    0
}

unsafe extern "C" fn shim_memory_import(out_addr: *mut u64, handle: IpcHandle, _flags: c_uint) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let Ok((shareable, alloc_bytes)) = decode_vmm_ipc_handle(&handle.bytes) else { return -1; };
    if let Some(exported) = acl_state().exported_vmm.lock().get(&shareable).copied() {
        *out_addr = exported.addr;
        return 0;
    }
    let mut dev_id: c_int = 0;
    let dev_rc = (acl.get_device)(&mut dev_id);
    if dev_rc != 0 { return dev_rc; }
    let mut imp_phy: Handle = std::ptr::null_mut();
    let rc = (acl.mem_import_shareable)(shareable, dev_id, &mut imp_phy);
    if rc != 0 { return rc; }
    let mut ptr: Handle = std::ptr::null_mut();
    let res_rc = (acl.reserve_mem_address)(&mut ptr, alloc_bytes, 0, std::ptr::null_mut(), 0);
    if res_rc != 0 {
        let _ = (acl.free_physical)(imp_phy);
        return res_rc;
    }
    let map_rc = (acl.map_mem)(ptr, alloc_bytes, 0, imp_phy, 0);
    if map_rc != 0 {
        let _ = (acl.release_mem_address)(ptr);
        let _ = (acl.free_physical)(imp_phy);
        return map_rc;
    }
    let addr = ptr as usize as u64;
    acl_state().imported_vmm.lock().insert(addr, imp_phy as usize);
    *out_addr = addr;
    0
}

unsafe extern "C" fn shim_memory_close(addr: u64) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let Some(imp_phy) = acl_state().imported_vmm.lock().remove(&addr) else { return 0; };
    let ptr = addr as usize as Handle;
    let mut rc = (acl.unmap_mem)(ptr);
    let r_rel = (acl.release_mem_address)(ptr);
    if rc == 0 && r_rel != 0 { rc = r_rel; }
    let r_free = (acl.free_physical)(imp_phy as Handle);
    if rc == 0 && r_free != 0 { rc = r_free; }
    rc
}

unsafe extern "C" fn shim_event_export(out_handle: *mut IpcHandle, event: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    if event.is_null() { return -1; }
    let ev = &*(event.cast::<NpuEvent>());
    let mut guard = ev.notify.lock();
    match &*guard {
        NpuNotifyState::Exported { key, .. } => {
            let mut buf = [0u8; 64];
            let raw = key.as_bytes();
            let len = raw.len().min(63);
            buf[..len].copy_from_slice(&raw[..len]);
            (*out_handle).bytes = buf;
            0
        }
        NpuNotifyState::Local => {
            let mut notify: Handle = std::ptr::null_mut();
            let rc = (acl.create_notify)(&mut notify, 0);
            if rc != 0 { return rc; }
            let mut raw = [0u8; 128];
            let ek = (acl.notify_export_key)(notify, raw.as_mut_ptr().cast(), raw.len(), 0);
            if ek != 0 {
                let _ = (acl.destroy_notify)(notify);
                return ek;
            }
            let Ok(key_cstr) = handle_key_str(&raw) else {
                let _ = (acl.destroy_notify)(notify);
                return -1;
            };
            let key_bytes = key_cstr.as_bytes();
            if key_bytes.len() >= 64 {
                let _ = (acl.destroy_notify)(notify);
                return -1;
            }
            let mut buf = [0u8; 64];
            buf[..key_bytes.len()].copy_from_slice(key_bytes);
            let key_str = key_cstr.to_string_lossy().into_owned();
            acl_state().exported_notifies.lock().insert(key_str.clone(), (notify as usize, ev.ctx as usize));
            *guard = NpuNotifyState::Exported {
                notify,
                key: key_str,
                wait_stream: None,
                wait_enqueued: false,
            };
            (*out_handle).bytes = buf;
            0
        }
        NpuNotifyState::Imported { .. } => -1,
    }
}

unsafe extern "C" fn shim_event_import(out_event: *mut Handle, handle: IpcHandle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let Ok(key) = handle_key_str(&handle.bytes) else { return -1; };
    let mut notify: Handle = std::ptr::null_mut();
    let rc = (acl.notify_import_by_key)(&mut notify, key.as_ptr(), 0);
    if rc != 0 { return rc; }
    let mut local_event: Handle = std::ptr::null_mut();
    let ev_rc = (acl.create_event)(&mut local_event, ACL_EVENT_SYNC);
    if ev_rc != 0 {
        let _ = (acl.destroy_notify)(notify);
        return ev_rc;
    }
    let mut ctx: Handle = std::ptr::null_mut();
    let _ = (acl.get_current_context)(&mut ctx);
    let boxed = Box::into_raw(Box::new(NpuEvent {
        local_event,
        ctx,
        notify: Mutex::new(NpuNotifyState::Imported { notify }),
    }));
    *out_event = boxed.cast();
    0
}

unsafe extern "C" fn shim_h2d(dst: u64, src: *const c_void, bytes: usize, stream: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    (acl.memcpy_async)(dst as usize as Handle, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream)
}

unsafe extern "C" fn shim_d2h(dst: Handle, src: u64, bytes: usize, stream: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    (acl.memcpy_async)(dst, bytes, src as usize as *const c_void, bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream)
}

unsafe extern "C" fn shim_d2d(dst: u64, src: u64, bytes: usize, stream: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    (acl.memcpy_async)(dst as usize as Handle, bytes, src as usize as *const c_void, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream)
}

unsafe extern "C" fn shim_peer(dst: u64, dst_ctx: Handle, src: u64, src_ctx: Handle, bytes: usize, stream: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return -1; };
    let pair = {
        let devs = acl_state().context_devices.lock();
        match (devs.get(&(dst_ctx as usize)), devs.get(&(src_ctx as usize))) {
            (Some(&d_dev), Some(&s_dev)) if d_dev != s_dev => Some((d_dev, s_dev)),
            _ => None,
        }
    };
    if let Some((d_dev, s_dev)) = pair {
        if let (Some(can_peer), Some(enable_peer)) = (acl.can_access_peer, acl.enable_peer_access) {
            let fast_cached = (d_dev >= 0 && d_dev < 64 && s_dev >= 0 && s_dev < 64)
                && (acl_state().peer_enabled_mask[d_dev as usize]
                    .load(std::sync::atomic::Ordering::Acquire)
                    & (1u64 << (s_dev as u32)))
                    != 0
                && (acl_state().peer_enabled_mask[s_dev as usize]
                    .load(std::sync::atomic::Ordering::Acquire)
                    & (1u64 << (d_dev as u32)))
                    != 0;
            if !fast_cached {
                let mut peer_guard = acl_state().peer_enabled.lock();
                if peer_guard.insert((d_dev, s_dev)) {
                    let mut can: c_int = 0;
                    if can_peer(&mut can, d_dev, s_dev) == 0 && can != 0 {
                        let _ = enable_peer(s_dev, 0);
                    }
                    if d_dev >= 0 && d_dev < 64 && s_dev >= 0 && s_dev < 64 {
                        acl_state().peer_enabled_mask[d_dev as usize]
                            .fetch_or(1u64 << (s_dev as u32), std::sync::atomic::Ordering::Release);
                    }
                }
                if peer_guard.insert((s_dev, d_dev)) {
                    let mut can: c_int = 0;
                    if can_peer(&mut can, s_dev, d_dev) == 0 && can != 0 {
                        let mut prev_ctx: Handle = std::ptr::null_mut();
                        let _ = (acl.get_current_context)(&mut prev_ctx);
                        if (acl.set_current_context)(src_ctx) == 0 {
                            let _ = enable_peer(d_dev, 0);
                            if !prev_ctx.is_null() {
                                let _ = (acl.set_current_context)(prev_ctx);
                            }
                        }
                    }
                    if d_dev >= 0 && d_dev < 64 && s_dev >= 0 && s_dev < 64 {
                        acl_state().peer_enabled_mask[s_dev as usize]
                            .fetch_or(1u64 << (d_dev as u32), std::sync::atomic::Ordering::Release);
                    }
                }
            }
        }
        if let Some(set_access) = acl.mem_set_access {
            static MEM_SET_ACCESS_UNSUPPORTED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            let src_region = if MEM_SET_ACCESS_UNSUPPORTED.load(std::sync::atomic::Ordering::Relaxed) {
                None
            } else {
                let allocs = acl_state().allocs.lock();
                allocs
                    .range(..=src)
                    .next_back()
                    .and_then(|(&base, alloc)| {
                        let end = base.saturating_add(alloc.bytes as u64);
                        (src < end).then_some((base, alloc.bytes))
                    })
            };
            if let Some((base, alloc_bytes)) = src_region {
                if acl_state().peer_vmm_access.lock().insert((base, d_dev)) {
                    let desc = AclMemAccessDesc {
                        flags: ACL_RT_MEM_ACCESS_FLAGS_READWRITE,
                        location: AclMemLocation {
                            id: d_dev as u32,
                            location_type: ACL_MEM_LOCATION_TYPE_DEVICE,
                        },
                        rsv: [0u8; 12],
                    };
                    let mut prev_ctx: Handle = std::ptr::null_mut();
                    let _ = (acl.get_current_context)(&mut prev_ctx);
                    let rc = if (acl.set_current_context)(src_ctx) == 0 {
                        let set_rc = set_access(base as usize as Handle, alloc_bytes, &desc, 1);
                        if !prev_ctx.is_null() {
                            let _ = (acl.set_current_context)(prev_ctx);
                        }
                        set_rc
                    } else {
                        set_access(base as usize as Handle, alloc_bytes, &desc, 1)
                    };
                    if rc == ACL_ERROR_RT_FEATURE_NOT_SUPPORT {
                        MEM_SET_ACCESS_UNSUPPORTED.store(true, std::sync::atomic::Ordering::Relaxed);
                    } else if rc != 0 {
                        acl_state().peer_vmm_access.lock().remove(&(base, d_dev));
                        return rc;
                    }
                }
            }
        }
    }
    (acl.memcpy_async)(dst as usize as Handle, bytes, src as usize as *const c_void, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream)
}

unsafe extern "C" fn shim_host_register(ptr: Handle, bytes: usize, _flags: c_uint) -> c_int {
    let Ok(acl) = acl_fns() else { return 1; };
    let Some(register) = acl.host_register else { return ACL_ERROR_RT_FEATURE_NOT_SUPPORT; };
    if ptr.is_null() || bytes == 0 {
        return 1;
    }
    let mut mapped_ptr: Handle = std::ptr::null_mut();
    register(ptr, bytes as u64, ACL_HOST_REGISTER_MAPPED, &mut mapped_ptr)
}

unsafe extern "C" fn shim_host_unregister(ptr: Handle) -> c_int {
    let Ok(acl) = acl_fns() else { return 1; };
    let Some(unregister) = acl.host_unregister else { return ACL_ERROR_RT_FEATURE_NOT_SUPPORT; };
    if ptr.is_null() {
        return 0;
    }
    unregister(ptr)
}

pub(super) fn load_api() -> Result<Api> {
    let acl = acl_fns()?;
    let host_register_override = if acl.host_register.is_some() && acl.host_unregister.is_some() {
        Some(HostRegisterApi {
            register: shim_host_register,
            unregister: shim_host_unregister,
        })
    } else {
        None
    };
    Ok(Api {
        init: shim_init,
        device: shim_device,
        retain: shim_retain,
        release: shim_release,
        push: shim_push,
        pop: shim_pop,
        allocate: shim_allocate,
        free: shim_free,
        host_allocate: shim_host_allocate,
        host_free: shim_host_free,
        stream: shim_stream,
        stream_free: shim_stream_free,
        stream_callback: shim_stream_callback,
        synchronize: shim_synchronize,
        context_synchronize: shim_context_synchronize,
        stream_context: shim_stream_context,
        event_create: shim_event_create,
        event_record: shim_event_record,
        stream_wait_event: shim_stream_wait_event,
        event_query: shim_event_query,
        event_free: shim_event_free,
        uuid: shim_uuid,
        memory_export: shim_memory_export,
        memory_import: shim_memory_import,
        memory_close: shim_memory_close,
        event_export: shim_event_export,
        event_import: shim_event_import,
        h2d: shim_h2d,
        d2h: shim_d2h,
        d2d: shim_d2d,
        peer: shim_peer,
        event_rearm: Some(shim_event_rearm),
        host_register_override,
        _library: Library(std::ptr::null_mut()),
    })
}

fn current_bare_tgid() -> Option<i32> {
    static CACHED_TGID: Mutex<Option<(i32, i32)>> = Mutex::new(None);
    let current_pid = unsafe { libc::getpid() };
    if let Some((cached_pid, cached_tgid)) = *CACHED_TGID.lock() {
        if cached_pid == current_pid {
            return Some(cached_tgid);
        }
    }
    let acl = acl_fns().ok()?;
    let resolved = unsafe {
        let _ = shim_init(0);
        if let Some(get_bare) = acl.get_bare_tgid {
            let mut tgid: c_uint = 0;
            if get_bare(&mut tgid) == 0 && tgid > 0 {
                i32::try_from(tgid).ok()
            } else {
                Some(current_pid)
            }
        } else {
            Some(current_pid)
        }
    }?;
    *CACHED_TGID.lock() = Some((current_pid, resolved));
    Some(resolved)
}

fn authorize_ipc_mem_peer(handle: &[u8], peer_tgid: i32) -> Result<()> {
    let (shareable, _) = decode_vmm_ipc_handle(handle)?;
    if current_bare_tgid() == Some(peer_tgid) {
        return Ok(());
    }
    if acl_state().authorized_vmm_peers.lock().contains(&(shareable, peer_tgid)) {
        return Ok(());
    }
    let acl = acl_fns()?;
    let ctx = acl_state().exported_vmm.lock().get(&shareable).map(|entry| entry.ctx).unwrap_or(0);
    unsafe {
        let mut prev: Handle = std::ptr::null_mut();
        if ctx != 0 {
            let _ = (acl.get_current_context)(&mut prev);
            let _ = (acl.set_current_context)(ctx as Handle);
        }
        let mut pid = peer_tgid;
        let rc = (acl.mem_set_pid_shareable)(shareable, &mut pid, 1);
        if !prev.is_null() {
            let _ = (acl.set_current_context)(prev);
        }
        if rc != 0 {
            return Err(DataFlowError::Transfer(format!("aclrtMemSetPidToShareableHandle({peer_tgid}): {rc}")));
        }
    }
    acl_state().authorized_vmm_peers.lock().insert((shareable, peer_tgid));
    Ok(())
}

fn authorize_ipc_notify_peer(handle: &[u8], peer_tgid: i32) -> Result<()> {
    let acl = acl_fns()?;
    let key = handle_key_str(handle)?;
    let key_owned = key.to_string_lossy().into_owned();
    if acl_state().authorized_notify_peers.lock().contains(&(key_owned.clone(), peer_tgid)) {
        return Ok(());
    }
    let Some((notify, ctx)) = acl_state().exported_notifies.lock().get(&key_owned).copied() else {
        return Err(DataFlowError::Invalid("unknown Ascend IPC notify key".into()));
    };
    unsafe {
        let mut prev: Handle = std::ptr::null_mut();
        if ctx != 0 {
            let _ = (acl.get_current_context)(&mut prev);
            let _ = (acl.set_current_context)(ctx as Handle);
        }
        let mut pid = peer_tgid;
        let rc = (acl.notify_set_import_pid)(notify as Handle, &mut pid, 1);
        if !prev.is_null() {
            let _ = (acl.set_current_context)(prev);
        }
        if rc != 0 {
            return Err(DataFlowError::Transfer(format!("aclrtNotifySetImportPid({peer_tgid}): {rc}")));
        }
    }
    acl_state().authorized_notify_peers.lock().insert((key_owned, peer_tgid));
    Ok(())
}

/// Ascend NPU runtime implementation backed by dynamically loaded `libascendcl.so`.
#[derive(Default)]
pub struct NpuDeviceRuntime;

impl NpuDeviceRuntime {
    pub const CAPABILITIES: DeviceCapabilities = DeviceCapabilities {
        kind: DeviceKind::Npu,
        ipc_handle_kind: DeviceIpcHandleKind::AscendShareableVmm,
        requires_ipc_peer_pid_auth: true,
        host_pin_registration: true,
        host_devicemap_ptr: false,
        peer_dma: true,
        async_stream_callback: true,
        direct_rdma: false,
        strided_copy_kernel: false,
        huge_page_align_bytes: 2 * 1024 * 1024,
    };
}

impl DeviceRuntime for NpuDeviceRuntime {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Npu
    }

    fn library_name(&self) -> &'static str {
        ASCEND_ACL_LIBRARY
    }

    fn probe_available(&self) -> bool {
        let Ok(name) = CString::new(ASCEND_ACL_LIBRARY) else {
            return false;
        };
        unsafe {
            let handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if handle.is_null() {
                return false;
            }
            libc::dlclose(handle);
            true
        }
    }

    fn capabilities(&self, _ordinal: u32) -> Result<DeviceCapabilities> {
        Ok(Self::CAPABILITIES)
    }

    fn authorize_memory_handle_peer(&self, _ordinal: u32, handle: &[u8], peer_pid: i32) -> Result<()> {
        authorize_ipc_mem_peer(handle, peer_pid)
    }

    fn current_ipc_peer_id(&self) -> Option<i32> {
        current_bare_tgid()
    }

    fn authorize_pool_descriptor_peer(
        &self,
        descriptor: &DevicePoolDescriptor,
        peer_id: Option<i32>,
    ) -> Result<()> {
        let Some(tgid) = peer_id else {
            return Err(DataFlowError::Invalid("Ascend NPU pool import requires peer_tgid".into()));
        };
        authorize_ipc_mem_peer(&descriptor.handle, tgid)
    }

    fn authorize_ipc_descriptor_peer(
        &self,
        descriptor: &DeviceIpcDescriptor,
        peer_id: Option<i32>,
    ) -> Result<()> {
        let Some(tgid) = peer_id else {
            return Err(DataFlowError::Invalid("Ascend NPU IPC import requires peer_tgid".into()));
        };
        for view in &descriptor.views {
            authorize_ipc_mem_peer(&view.handle, tgid)?;
        }
        if !descriptor.event.is_empty() {
            authorize_ipc_notify_peer(&descriptor.event, tgid)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::backends::device::runtime::runtime_for;

    #[test]
    fn npu_runtime_contract_exposes_ascend_capabilities_and_fails_closed() {
        let runtime = runtime_for(DeviceKind::Npu);
        assert_eq!(runtime.kind(), DeviceKind::Npu);
        assert_eq!(runtime.library_name(), ASCEND_ACL_LIBRARY);
        assert_eq!(runtime.transfer_engine_location(3), "npu:3");

        let caps = runtime.capabilities(0).unwrap();
        assert_eq!(caps.kind, DeviceKind::Npu);
        assert_eq!(caps.ipc_handle_kind, DeviceIpcHandleKind::AscendShareableVmm);
        assert!(caps.requires_ipc_peer_pid_auth);
        assert!(!caps.host_devicemap_ptr);
        assert!(!caps.direct_rdma);

        assert!(!runtime.prepare_direct_rdma(0, 0x1000, 4096).unwrap());
        assert!(runtime.authorize_memory_handle_peer(0, &[1, 2], 42).is_err());
        assert!(runtime.flush_remote_write_visibility(0).is_err());
        if runtime.probe_available() {
            let addr = runtime.allocate_arena(0, 4096).expect("allocate NPU arena via DeviceRuntime");
            assert_ne!(addr, 0);
            runtime.free_arena(0, addr).expect("free NPU arena via DeviceRuntime");
        } else {
            assert!(runtime.allocate_arena(0, 4096).is_err());
            assert!(runtime.export_memory_handle(0, 0x1000, 4096).is_err());
            assert!(runtime.record_stream_completion(0, 0).is_err());
        }
    }

    #[test]
    fn cuda_runtime_contract_preserves_existing_metadata_and_location() {
        let runtime = runtime_for(DeviceKind::Cuda);
        assert_eq!(runtime.kind(), DeviceKind::Cuda);
        assert_eq!(runtime.library_name(), "libcuda.so.1");
        assert_eq!(runtime.transfer_engine_location(2), "cuda:2");
        let caps = runtime.capabilities(0).unwrap();
        assert_eq!(caps.ipc_handle_kind, DeviceIpcHandleKind::CudaFixed64);
        assert!(!caps.requires_ipc_peer_pid_auth);
        assert!(caps.host_devicemap_ptr);
    }

    #[test]
    fn npu_device_arena_wave_and_pool_descriptor_roundtrip_on_hardware() {
        if !NpuDeviceRuntime::default().probe_available() {
            return;
        }
        let mut devices = vec![
            crate::memory::backends::device::Device::new_with_kind(DeviceKind::Npu, 0, 2, 4096)
                .expect("create Ascend NPU 0 arena"),
            crate::memory::backends::device::Device::new_with_kind(DeviceKind::Npu, 1, 2, 4096)
                .expect("create Ascend NPU 1 arena"),
        ];
        for (ordinal, device) in devices.iter_mut().enumerate() {
            assert!(crate::memory::backend::Backing::healthy(device));
            assert_eq!(device.kind(), DeviceKind::Npu);
            let desc = device.pool_descriptor(2).expect("export NPU pool descriptor");
            assert_eq!(desc.kind, DeviceKind::Npu);
            assert_eq!(desc.bytes, 8192);
            assert!(desc.handle.iter().any(|&b| b != 0));

            let mut wave = device.wave(4096).expect("checkout NPU wave");
            let fill = 0x5A_u8.wrapping_add(ordinal as u8);
            wave.staging().fill(fill);
            let addr = device.address(0, 0);
            omni_native_runtime::task::block_on(wave.execute_async(&[
                crate::memory::backends::device::Copy::Upload { target: addr, staging: 0, bytes: 4096 }
            ])).expect("async H2D upload on Ascend NPU");
            wave.staging().fill(0x00);
            omni_native_runtime::task::block_on(wave.execute_async(&[
                crate::memory::backends::device::Copy::Download { source: addr, staging: 0, bytes: 4096 }
            ])).expect("async D2H download on Ascend NPU");
            assert!(wave.staging().iter().all(|&b| b == fill));
            drop(wave);
            assert!(crate::memory::backend::Backing::healthy(device));
        }
        for device in &mut devices {
            crate::memory::backend::Backing::retire(device).expect("retire NPU device");
        }
    }
}
