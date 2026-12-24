//! Optional shared V1/V2 CUDA batch ABI. The library is built from
//! data_flow/kernels; deployments without nvcc keep the driver DMA path.
use super::{Copy,Handle};
#[cfg(not(test))]
use std::{ffi::{c_void,CString},sync::{OnceLock,atomic::{AtomicBool,Ordering}}};

#[cfg(not(test))]
type Batch=unsafe extern "C" fn(*const *const c_void,*const *mut c_void,usize,usize,i32,Handle)->i32;
#[cfg(not(test))]
type Stub=unsafe extern "C" fn()->bool;
#[cfg(not(test))]
type DriverVersion=unsafe extern "C" fn(*mut i32)->i32;
#[cfg(not(test))]
struct Kernels {batch:Batch}
#[cfg(not(test))]
unsafe impl Send for Kernels {}
#[cfg(not(test))]
unsafe impl Sync for Kernels {}

#[cfg(not(test))]
fn kernel_library_candidates() -> Vec<std::path::PathBuf> {
    let mut paths = Vec::new();
    if let Ok(path) = std::env::var("OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY") {
        if !path.is_empty() {
            paths.push(std::path::PathBuf::from(path));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("tensor_kernels.so");
            if !paths.contains(&sibling) {
                paths.push(sibling);
            }
        }
    }
    let fallback = std::path::PathBuf::from(format!("{}/kernels/tensor_kernels.so", env!("CARGO_MANIFEST_DIR")));
    if !paths.contains(&fallback) {
        paths.push(fallback);
    }
    paths
}

#[cfg(not(test))]
fn load()->Option<Kernels> {
    // CUDA 12.9's runtime batch API is unavailable on older drivers. Check
    // the driver first so a failed trial submission cannot affect a wave.
    unsafe {
        let driver=libc::dlopen(c"libcuda.so.1".as_ptr(),libc::RTLD_NOW|libc::RTLD_LOCAL);
        if driver.is_null() {return None;}
        let symbol=libc::dlsym(driver,c"cuDriverGetVersion".as_ptr());
        let mut version=0;
        let supported=!symbol.is_null()
            && std::mem::transmute::<*mut c_void,DriverVersion>(symbol)(&mut version)==0
            && version>=12090;
        libc::dlclose(driver);
        if !supported {return None;}
    }
    for candidate in kernel_library_candidates() {
        let Some(path_str) = candidate.to_str() else { continue; };
        let Ok(path) = CString::new(path_str) else { continue; };
        unsafe {
            let handle = libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if handle.is_null() { continue; }
            let batch = libc::dlsym(handle, c"kvbm_kernels_memcpy_batch".as_ptr());
            let stub = libc::dlsym(handle, c"kvbm_kernels_is_stub_build".as_ptr());
            if batch.is_null() || stub.is_null() || std::mem::transmute::<*mut c_void, Stub>(stub)() {
                libc::dlclose(handle);
                continue;
            }
            // Keep the library loaded for the lifetime of these function pointers.
            return Some(Kernels { batch: std::mem::transmute::<*mut c_void, Batch>(batch) });
        }
    }
    None
}

#[cfg(test)]
pub(super) fn submit_batch(_copies:&[Copy],_staging:Handle,_stream:Handle)->Option<i32> {None}

#[cfg(not(test))]
pub(super) fn submit_batch(copies:&[Copy],staging:Handle,stream:Handle)->Option<i32> {
    static OLD_DRIVER:AtomicBool=AtomicBool::new(false);
    if OLD_DRIVER.load(Ordering::Relaxed) {return None;}
    if copies.len()<2 {return None;}
    let size=match copies.first()? {
        Copy::Download {bytes,..}|Copy::Upload {bytes,..}|Copy::DirectDownload {bytes,..}|Copy::DirectUpload {bytes,..}|Copy::Device {bytes,..}=>*bytes,
        Copy::Peer {..}=>return None,
    };
    if size==0 {return None;}
    let mut sources=Vec::with_capacity(copies.len());let mut targets=Vec::with_capacity(copies.len());
    for copy in copies {
        let (src,dst,bytes)=match *copy {
            Copy::Download {source,staging:offset,bytes}=>(source as usize,unsafe {staging.cast::<u8>().add(offset)} as usize,bytes),
            Copy::Upload {target,staging:offset,bytes}=>(unsafe {staging.cast::<u8>().add(offset)} as usize,target as usize,bytes),
            Copy::DirectDownload {source,host,bytes}=>(source as usize,host,bytes),
            Copy::DirectUpload {target,host,bytes}=>(host,target as usize,bytes),
            Copy::Device {source,target,bytes}=>(source as usize,target as usize,bytes),
            Copy::Peer {..}=>return None,
        };
        if bytes!=size {return None;}
        sources.push(src as *const c_void);targets.push(dst as *mut c_void);
    }
    let kernels=OnceLock::get_or_init(&KERNELS,load).as_ref()?;
    // Mode 0 tries the native CUDA batch API. The CUDA 12.9 runtime can
    // return cudaErrorCallRequiresNewerDriver (36) on a 550 driver before
    // accepting any copy; use the existing driver DMA route thereafter.
    let status=unsafe {(kernels.batch)(sources.as_ptr(),targets.as_ptr(),size,copies.len(),0,stream)};
    if status==36 {OLD_DRIVER.store(true,Ordering::Relaxed);return None;}
    if std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1")) {
        eprintln!("[ttft.v2.cuda.batch] copies={} bytes={} status={status}",copies.len(),size);
    }
    Some(status)
}
#[cfg(not(test))]
static KERNELS:OnceLock<Option<Kernels>>=OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(in crate::memory) struct StridedDescriptor {
    pub src: u64,
    pub dst: u64,
    pub src_stride: usize,
    pub dst_stride: usize,
    pub row_bytes: usize,
    pub num_rows: usize,
}

#[cfg(not(test))]
type StridedKernel = unsafe extern "C" fn(*const c_void, usize, Handle) -> i32;

#[cfg(not(test))]
struct StridedLib {
    kernel: StridedKernel,
}
#[cfg(not(test))]
unsafe impl Send for StridedLib {}
#[cfg(not(test))]
unsafe impl Sync for StridedLib {}

#[cfg(not(test))]
fn load_strided() -> Option<StridedLib> {
    let diag = std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref() == Some(std::ffi::OsStr::new("1"));
    for candidate in kernel_library_candidates() {
        let Some(path_str) = candidate.to_str() else { continue; };
        let Ok(path) = CString::new(path_str) else { continue; };
        unsafe {
            let handle = libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if handle.is_null() { continue; }
            let sym = libc::dlsym(handle, c"omni_flow_strided_copy_v1".as_ptr());
            let stub = libc::dlsym(handle, c"kvbm_kernels_is_stub_build".as_ptr());
            if sym.is_null() || stub.is_null() || std::mem::transmute::<*mut c_void, Stub>(stub)() {
                libc::dlclose(handle);
                continue;
            }
            if diag {
                eprintln!("[ttft.v2.cuda.strided] loaded={}", path_str);
            }
            return Some(StridedLib { kernel: std::mem::transmute::<*mut c_void, StridedKernel>(sym) });
        }
    }
    if diag {
        eprintln!("[ttft.v2.cuda.strided] unavailable candidates={:?}", kernel_library_candidates());
    }
    None
}

#[cfg(not(test))]
static STRIDED: OnceLock<Option<StridedLib>> = OnceLock::new();

#[cfg(test)]
pub(super) fn strided_available() -> bool { false }

#[cfg(not(test))]
pub(super) fn strided_available() -> bool {
    OnceLock::get_or_init(&STRIDED, load_strided).is_some()
}

#[cfg(test)]
pub(super) fn submit_strided(_descriptors_device_ptr: u64, _count: usize, _stream: Handle) -> Option<i32> { None }

#[cfg(not(test))]
pub(super) fn submit_strided(descriptors_device_ptr: u64, count: usize, stream: Handle) -> Option<i32> {
    if count == 0 { return Some(0); }
    let lib = OnceLock::get_or_init(&STRIDED, load_strided).as_ref()?;
    let status = unsafe { (lib.kernel)(descriptors_device_ptr as *const c_void, count, stream) };
    Some(status)
}
