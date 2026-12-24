//! PyTorch's public AOTI C ABI, resolved once from its explicitly bound library.
//! Current streams are thread local: capture MUST run on the business/owner
//! thread before transferring an operation to the native IO runtime.
use std::{collections::HashMap,ffi::{CString,c_void},path::Path,sync::Arc};
type Current=unsafe extern "C" fn(i32,*mut *mut c_void)->i32;
struct Library {handle:*mut c_void,pid:u32}
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Drop for Library {fn drop(&mut self){if self.pid==std::process::id(){unsafe {libc::dlclose(self.handle);}}}}
#[derive(Clone)]
pub struct CudaStreams {library:Arc<Library>,current:Current,pid:u32,devices:Arc<Vec<u32>>,snapshot:Option<Arc<HashMap<u32,u64>>>}
pub type AcceleratorStreams = CudaStreams;
impl CudaStreams {
    pub fn load(path:&Path)->Result<Self,String> {
        use std::os::unix::ffi::OsStrExt;
        let path=CString::new(path.as_os_str().as_bytes()).map_err(|e|e.to_string())?;
        unsafe {
            let handle=libc::dlopen(path.as_ptr(),libc::RTLD_NOW|libc::RTLD_LOCAL);
            if handle.is_null(){return Err("cannot load explicitly bound PyTorch accelerator library".into());}
            let library=Arc::new(Library {handle,pid:std::process::id()});
            let symbol = crate::accelerator::AcceleratorKind::ALL
                .iter()
                .find_map(|kind| {
                    let ptr = libc::dlsym(handle, kind.aoti_current_stream_symbol().as_ptr());
                    (!ptr.is_null()).then_some(ptr)
                })
                .unwrap_or(std::ptr::null_mut());
            if symbol.is_null(){return Err("PyTorch library lacks the required AOTI current accelerator stream ABI".into());}
            Ok(Self {library,current:std::mem::transmute::<*mut c_void,Current>(symbol),pid:std::process::id(),devices:Arc::new(vec![]),snapshot:None})
        }
    }
    /// Identity of the actual retained loader/provider and C ABI entrypoint,
    /// never equality of a caller-supplied path or a Python adapter type.
    pub fn same_provider(&self,other:&Self)->Result<bool,String> {
        if self.pid!=std::process::id()||other.pid!=std::process::id() {
            return Err("CUDA stream binding inherited across fork".into());
        }
        Ok(self.library.handle==other.library.handle&&std::ptr::fn_addr_eq(self.current,other.current))
    }
    /// Only narrow the original startup coverage. A projection cannot expand
    /// immutable Client device support or manufacture initialized devices.
    pub fn project_devices(&self,devices:Vec<u32>)->Result<Self,String> {
        if self.pid!=std::process::id() {return Err("CUDA stream binding inherited across fork".into());}
        if devices.iter().any(|device|!self.devices.contains(device)) {
            return Err("CUDA device is outside original Client stream binding coverage".into());
        }
        Ok(self.clone().with_devices(devices))
    }
    /// Immutable deployment device coverage; this does not capture TLS yet.
    pub fn with_devices(mut self,devices:Vec<u32>)->Self {self.devices=Arc::new(devices);self}
    pub fn bound_devices(&self)->&[u32] {&self.devices}
    pub fn capture_bound(&self)->Result<HashMap<u32,u64>,String> {self.capture(&self.devices)}
    /// Freeze only stream handles on the submitting thread. Source events and
    /// IO remain deferred until the native transaction accepts the sources.
    pub fn snapshot(&self)->Result<Self,String> {
        let values=self.capture(&self.devices)?;
        let mut reader=self.clone();reader.snapshot=Some(Arc::new(values));Ok(reader)
    }
    pub fn capture(&self,devices:&[u32])->Result<HashMap<u32,u64>,String> {
        if self.pid!=std::process::id(){return Err("CUDA stream binding inherited across fork".into());}
        if let Some(snapshot)=&self.snapshot {
            return devices.iter().map(|&device|snapshot.get(&device).copied().map(|stream|(device,stream))
                .ok_or_else(||format!("CUDA device {device} is outside captured stream coverage"))).collect();
        }
        let _keep_library=&self.library;
        devices.iter().map(|&device| {
            let index=i32::try_from(device).map_err(|_|"CUDA device index overflow".to_owned())?;
            let mut stream=std::ptr::null_mut();
            let status=unsafe {(self.current)(index,&mut stream)};
            if status!=0 {return Err(format!("PyTorch current CUDA stream failed for device {device}: {status}"));}
            Ok((device,stream as usize as u64))
        }).collect()
    }
}
