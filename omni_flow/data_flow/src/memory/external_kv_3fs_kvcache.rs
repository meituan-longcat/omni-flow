//! Dynamic (`dlopen`) DeepSeek 3FS `vnext` native KVCache SDK adapter.
//!
//! Matches `deepseek-ai/3FS/src/client/kvcache/lib/KvCacheLib.h` via a thin,
//! ABI-stable C bridge (`omni_flow/data_flow/csrc/hf3fs_kvcache_c_bridge.cpp`)
//! so OmniFlow compiles with zero compile-time C++ / 3FS SDK dependency and
//! bypasses FUSE + FoundationDB completely when running on a 3FS `vnext` cluster.
//!
//! Key capabilities preserved 1-to-1 with DeepSeek 3FS `vnext`:
//! - `BlobKey { key, root, depth }` tree-aware sharding across `chains_per_tree`
//! - `register_io_buf(base, size, numa)` RDMA MR registration directly over our
//!   dual-registered GPU/NPU passthrough slabs (zero CPU copy from/to RDMA!)
//! - `check()` fast-path remote dedup BEFORE issuing GPU/NPU D2H DMA
//! - `read(..., WITHOUT_TOUCH | NORMAL)` with optional EC parity buffer margin
//! - `write()` & `remove()` with microsecond deadlines

use super::external_kv_slab::{BackingSlab, SlabTransportRegistration};
use crate::types::{DataFlowError, Result};
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    os::unix::ffi::OsStrExt,
    path::Path,
    sync::Arc,
};

pub(super) const KVCACHE_READ_MODE_NORMAL: u8 = 0;
pub(super) const KVCACHE_READ_MODE_WITHOUT_TOUCH: u8 = 1;
const KVCACHE_STATUS_BLOB_ALREADY_EXISTS: i32 = 7030;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KvCacheWriteOutcome {
    Written,
    AlreadyExists,
    Failed,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CBlobKey {
    pub key_ptr: *const u8,
    pub key_len: usize,
    pub root_ptr: *const u8,
    pub root_len: usize,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CReadReq {
    pub key: CBlobKey,
    pub buf_handle: *mut c_void,
    pub buf_offset: u64,
    pub buf_len: u64,
    pub data_length: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CWriteReq {
    pub key: CBlobKey,
    pub buf_handle: *mut c_void,
    pub buf_offset: u64,
    pub buf_len: u64,
    pub data_length: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct COpResult {
    /// 0 = OK, 1 = NotFound (for read/check), negative/other = 3FS StatusCode error.
    pub status: i32,
    pub data_length: u64,
}

type InitFn = unsafe extern "C" fn() -> c_int;
type CreateFromMgmtdFn = unsafe extern "C" fn(*const c_char, c_int, *mut *mut c_void) -> c_int;
type CreateInMemoryFn = unsafe extern "C" fn(c_int, *mut *mut c_void) -> c_int;
type DestroyClientFn = unsafe extern "C" fn(*mut c_void);
type OpenTableFn = unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> c_int;
type CloseTableFn = unsafe extern "C" fn(*mut c_void);
type RegisterBufFn = unsafe extern "C" fn(*mut c_void, *mut u8, usize, c_int, *mut *mut c_void) -> c_int;
type UnregisterBufFn = unsafe extern "C" fn(*mut c_void);
type CheckFn = unsafe extern "C" fn(*mut c_void, *const CBlobKey, usize, u64, *mut COpResult) -> c_int;
type ReadFn = unsafe extern "C" fn(*mut c_void, *const CReadReq, usize, u64, u8, *mut COpResult) -> c_int;
type WriteFn = unsafe extern "C" fn(*mut c_void, *const CWriteReq, usize, u64, *mut COpResult) -> c_int;
type RemoveFn = unsafe extern "C" fn(*mut c_void, *const CBlobKey, usize, u64, *mut COpResult) -> c_int;

struct Library(*mut c_void);
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Drop for Library {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { libc::dlclose(self.0); }
        }
    }
}

fn dl_error() -> String {
    let err = unsafe { libc::dlerror() };
    if err.is_null() {
        "unknown loader error".into()
    } else {
        unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned()
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &'static [u8]) -> Result<T> {
    libc::dlerror();
    let sym = libc::dlsym(handle, name.as_ptr().cast());
    if sym.is_null() {
        let label = CStr::from_bytes_with_nul(name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Err(DataFlowError::Transfer(format!(
            "missing 3FS KVCache C-bridge symbol {label}: {}",
            dl_error()
        )));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&sym))
}

struct KvCacheApi {
    init: InitFn,
    create_from_mgmtd: CreateFromMgmtdFn,
    create_in_memory: Option<CreateInMemoryFn>,
    destroy_client: DestroyClientFn,
    open_table: OpenTableFn,
    close_table: CloseTableFn,
    register_buf: RegisterBufFn,
    unregister_buf: UnregisterBufFn,
    check: CheckFn,
    read: ReadFn,
    write: WriteFn,
    remove: RemoveFn,
    _library: Library,
}

unsafe impl Send for KvCacheApi {}
unsafe impl Sync for KvCacheApi {}

impl KvCacheApi {
    fn load(path: &Path) -> Result<Arc<Self>> {
        if !path.is_absolute() {
            return Err(DataFlowError::Invalid(
                "external_kv.kvcache_library must be an absolute path".into(),
            ));
        }
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| DataFlowError::Invalid("NUL in kvcache_library path".into()))?;
        let flags = libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_DEEPBIND;
        let mut handle = unsafe { libc::dlopen(c_path.as_ptr(), flags) };
        if handle.is_null() {
            handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        }
        if handle.is_null() {
            return Err(DataFlowError::Transfer(format!(
                "failed to load 3FS KVCache bridge {}: {}",
                path.display(),
                dl_error()
            )));
        }
        let library = Library(handle);
        unsafe {
            let create_in_memory = {
                let sym = libc::dlsym(handle, b"hf3fs_kvcache_c_create_in_memory\0".as_ptr().cast());
                if sym.is_null() {
                    None
                } else {
                    Some(std::mem::transmute_copy::<*mut c_void, CreateInMemoryFn>(&sym))
                }
            };
            Ok(Arc::new(Self {
                init: load_sym(handle, b"hf3fs_kvcache_c_init\0")?,
                create_from_mgmtd: load_sym(handle, b"hf3fs_kvcache_c_create_from_mgmtd\0")?,
                create_in_memory,
                destroy_client: load_sym(handle, b"hf3fs_kvcache_c_destroy_client\0")?,
                open_table: load_sym(handle, b"hf3fs_kvcache_c_open_table\0")?,
                close_table: load_sym(handle, b"hf3fs_kvcache_c_close_table\0")?,
                register_buf: load_sym(handle, b"hf3fs_kvcache_c_register_io_buf\0")?,
                unregister_buf: load_sym(handle, b"hf3fs_kvcache_c_unregister_io_buf\0")?,
                check: load_sym(handle, b"hf3fs_kvcache_c_check\0")?,
                read: load_sym(handle, b"hf3fs_kvcache_c_read\0")?,
                write: load_sym(handle, b"hf3fs_kvcache_c_write\0")?,
                remove: load_sym(handle, b"hf3fs_kvcache_c_remove\0")?,
                _library: library,
            }))
        }
    }
}

/// RDMA MR registration (`IoBufHandle`) bound to a `BackingSlab` for zero-copy
/// 3FS `vnext` KVCache reads and writes.
pub(super) struct RegisteredKvCacheSlab {
    buf_handle: *mut c_void,
    api: Arc<KvCacheApi>,
}

unsafe impl Send for RegisteredKvCacheSlab {}
unsafe impl Sync for RegisteredKvCacheSlab {}

impl SlabTransportRegistration for RegisteredKvCacheSlab {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Drop for RegisteredKvCacheSlab {
    fn drop(&mut self) {
        if !self.buf_handle.is_null() {
            unsafe { (self.api.unregister_buf)(self.buf_handle); }
            self.buf_handle = std::ptr::null_mut();
        }
    }
}

/// Tree-structured blob key matching DeepSeek 3FS `vnext` `KvBlobKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct KvCacheBlobKey {
    pub key: [u8; 16],
    pub root: [u8; 16],
    pub depth: u32,
}

impl KvCacheBlobKey {
    pub(super) fn as_c(&self) -> CBlobKey {
        CBlobKey {
            key_ptr: self.key.as_ptr(),
            key_len: self.key.len(),
            root_ptr: self.root.as_ptr(),
            root_len: self.root.len(),
            depth: self.depth,
        }
    }
}

/// Native 3FS `vnext` KVCache client wrapper (`libhf3fs_kvcache.so` via C bridge).
pub(super) struct ThreeFsKvCacheDriver {
    api: Arc<KvCacheApi>,
    client: *mut c_void,
    table: *mut c_void,
    timeout_us: u64,
    read_mode: u8,
    /// EC buffer overhead multiplier numerator/denominator (e.g. 6/4 for 4+2 EC,
    /// 1/1 for CR). `KvCacheLib` requires `buf.size() >= dataLength * (k+m) / k`.
    ec_margin_num: u64,
    ec_margin_den: u64,
}

unsafe impl Send for ThreeFsKvCacheDriver {}
unsafe impl Sync for ThreeFsKvCacheDriver {}

impl ThreeFsKvCacheDriver {
    pub(super) fn open(
        library_path: &Path,
        launcher_config: Option<&Path>,
        table_name: &str,
        timeout_ms: u64,
        touch_on_read: bool,
    ) -> Result<Self> {
        let api = KvCacheApi::load(library_path)?;
        let init_rc = unsafe { (api.init)() };
        if init_rc != 0 {
            return Err(DataFlowError::Transfer(format!(
                "3FS KVCache init failed: rc={init_rc}"
            )));
        }
        let mut client: *mut c_void = std::ptr::null_mut();
        let create_rc = match launcher_config {
            Some(cfg) => {
                let c_cfg = CString::new(cfg.as_os_str().as_bytes())
                    .map_err(|_| DataFlowError::Invalid("NUL in kvcache_launcher_config".into()))?;
                // RuntimeConfigType::KVCACHE = 0
                unsafe { (api.create_from_mgmtd)(c_cfg.as_ptr(), 0, &mut client) }
            }
            None => {
                let Some(in_mem) = api.create_in_memory else {
                    return Err(DataFlowError::Invalid(
                        "three_fs_kvcache requires kvcache_launcher_config unless bridge provides create_in_memory".into(),
                    ));
                };
                unsafe { in_mem(1, &mut client) }
            }
        };
        if create_rc != 0 || client.is_null() {
            return Err(DataFlowError::Transfer(format!(
                "3FS KVCache client creation failed: rc={create_rc}"
            )));
        }
        let c_table = CString::new(table_name)
            .map_err(|_| DataFlowError::Invalid("NUL in kvcache_table".into()))?;
        let mut table: *mut c_void = std::ptr::null_mut();
        let open_rc = unsafe { (api.open_table)(client, c_table.as_ptr(), &mut table) };
        if open_rc != 0 || table.is_null() {
            unsafe { (api.destroy_client)(client); }
            return Err(DataFlowError::Transfer(format!(
                "3FS KVCache open_table({table_name}) failed: rc={open_rc}"
            )));
        }
        // Default 3/2 margin safely covers 4+2 EC (DeepSeek V4.1-Flash) and 10+2 EC (1.2x).
        Ok(Self {
            api,
            client,
            table,
            timeout_us: timeout_ms.saturating_mul(1000),
            read_mode: if touch_on_read {
                KVCACHE_READ_MODE_NORMAL
            } else {
                KVCACHE_READ_MODE_WITHOUT_TOUCH
            },
            ec_margin_num: 3,
            ec_margin_den: 2,
        })
    }

    /// Required RDMA slice size including EC parity scratch room (`>= data_len * (k+m)/k`).
    #[inline]
    pub(super) fn required_buf_len(&self, data_len: usize) -> usize {
        let scaled = (data_len as u128)
            .saturating_mul(self.ec_margin_num as u128)
            .div_ceil(self.ec_margin_den as u128) as usize;
        (scaled.max(data_len) + 4095) & !4095
    }

    /// Register a `BackingSlab`'s OS memory directly as a 3FS RDMA `IoBufHandle`.
    pub(super) fn register_slab(&self, slab: &mut BackingSlab) -> Result<()> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (self.api.register_buf)(
                self.client,
                slab.base_addr() as *mut u8,
                slab.capacity(),
                -1,
                &mut handle,
            )
        };
        if rc != 0 || handle.is_null() {
            return Err(DataFlowError::Transfer(format!(
                "3FS KVCache register_io_buf({}) failed: rc={rc}",
                slab.capacity()
            )));
        }
        slab.set_transport_registration(Box::new(RegisteredKvCacheSlab {
            buf_handle: handle,
            api: Arc::clone(&self.api),
        }));
        Ok(())
    }

    pub(super) fn check_batch(&self, keys: &[KvCacheBlobKey]) -> Result<Vec<bool>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let c_keys: Vec<CBlobKey> = keys.iter().map(KvCacheBlobKey::as_c).collect();
        let mut results = vec![COpResult::default(); keys.len()];
        let rc = unsafe {
            (self.api.check)(
                self.table,
                c_keys.as_ptr(),
                c_keys.len(),
                self.timeout_us,
                results.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(DataFlowError::Transfer(format!("3FS KVCache check failed: rc={rc}")));
        }
        Ok(results.into_iter().map(|r| r.status == 0).collect())
    }

    pub(super) fn write_from_slab(
        &self,
        slab: &BackingSlab,
        entries: &[(KvCacheBlobKey, usize, usize, usize)], // (key, slab_offset, buf_len, data_len)
    ) -> Result<Vec<KvCacheWriteOutcome>> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let Some(reg) = slab
            .transport_registration()
            .and_then(|r| r.as_any().downcast_ref::<RegisteredKvCacheSlab>())
        else {
            return Err(DataFlowError::Invalid(
                "3FS KVCache slab lacks RDMA IoBufHandle registration".into(),
            ));
        };
        let reqs: Vec<CWriteReq> = entries
            .iter()
            .map(|(key, off, buf_len, data_len)| CWriteReq {
                key: key.as_c(),
                buf_handle: reg.buf_handle,
                buf_offset: *off as u64,
                buf_len: *buf_len as u64,
                data_length: *data_len as u64,
            })
            .collect();
        let mut results = vec![COpResult::default(); reqs.len()];
        let rc = unsafe {
            (self.api.write)(
                self.table,
                reqs.as_ptr(),
                reqs.len(),
                self.timeout_us,
                results.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(DataFlowError::Quarantined(format!(
                "3FS KVCache write returned unconfirmed status rc={rc}"
            )));
        }
        Ok(results
            .into_iter()
            .map(|r| match r.status {
                0 => KvCacheWriteOutcome::Written,
                KVCACHE_STATUS_BLOB_ALREADY_EXISTS => KvCacheWriteOutcome::AlreadyExists,
                _ => KvCacheWriteOutcome::Failed,
            })
            .collect())
    }

    pub(super) fn read_into_slab(
        &self,
        slab: &BackingSlab,
        entries: &[(KvCacheBlobKey, usize, usize, usize)], // (key, slab_offset, buf_len, expected_data_len)
    ) -> Result<Vec<bool>> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let Some(reg) = slab
            .transport_registration()
            .and_then(|r| r.as_any().downcast_ref::<RegisteredKvCacheSlab>())
        else {
            return Err(DataFlowError::Invalid(
                "3FS KVCache slab lacks RDMA IoBufHandle registration".into(),
            ));
        };
        let reqs: Vec<CReadReq> = entries
            .iter()
            .map(|(key, off, buf_len, data_len)| CReadReq {
                key: key.as_c(),
                buf_handle: reg.buf_handle,
                buf_offset: *off as u64,
                buf_len: *buf_len as u64,
                data_length: *data_len as u64,
            })
            .collect();
        let mut results = vec![COpResult::default(); reqs.len()];
        let rc = unsafe {
            (self.api.read)(
                self.table,
                reqs.as_ptr(),
                reqs.len(),
                self.timeout_us,
                self.read_mode,
                results.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(DataFlowError::Quarantined(format!(
                "3FS KVCache read returned unconfirmed status rc={rc}"
            )));
        }
        Ok(results
            .into_iter()
            .zip(entries)
            .map(|(r, &(_, _, _, expected))| r.status == 0 && r.data_length as usize == expected)
            .collect())
    }

    #[allow(dead_code)]
    pub(super) fn remove_batch(&self, keys: &[KvCacheBlobKey]) -> Result<Vec<bool>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let c_keys: Vec<CBlobKey> = keys.iter().map(KvCacheBlobKey::as_c).collect();
        let mut results = vec![COpResult::default(); keys.len()];
        let rc = unsafe {
            (self.api.remove)(
                self.table,
                c_keys.as_ptr(),
                c_keys.len(),
                self.timeout_us,
                results.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(DataFlowError::Transfer(format!("3FS KVCache remove failed: rc={rc}")));
        }
        Ok(results.into_iter().map(|r| r.status == 0).collect())
    }
}

impl Drop for ThreeFsKvCacheDriver {
    fn drop(&mut self) {
        if !self.table.is_null() {
            unsafe { (self.api.close_table)(self.table); }
            self.table = std::ptr::null_mut();
        }
        if !self.client.is_null() {
            unsafe { (self.api.destroy_client)(self.client); }
            self.client = std::ptr::null_mut();
        }
    }
}
