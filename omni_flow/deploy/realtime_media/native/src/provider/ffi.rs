//! Versioned, byte/numerical-only ABI for an independently deployed component.
//! No Python symbol, callback or Rust trait object crosses this library boundary.
use super::{Failure, Kind};
use serde_json::Value;
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::Arc,
};
const ERROR_BYTES: usize = 4096;
type CreateAssets = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    c_int,
    *mut c_char,
    usize,
) -> *mut c_void;
type CreateDetector =
    unsafe extern "C" fn(*mut c_void, u32, f32, *mut u32, *mut c_char, usize) -> *mut c_void;
type Probability =
    unsafe extern "C" fn(*mut c_void, *const u8, usize, *mut f64, *mut c_char, usize) -> c_int;
type Reset = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int;
type Destroy = unsafe extern "C" fn(*mut c_void);
type DestroyDetector = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int;
#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}
struct Library {
    handle: NonNull<c_void>,
    pid: u32,
}
// SAFETY: this owns a POSIX dlopen reference, not a detector or a thread-local
// execution context. Immutable symbol calls may execute concurrently. The Arc
// containing it outlives all ABI handles and function pointers; dlclose runs
// only when those owners have gone away. A fork never authorizes new calls.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Library {
    #[cfg(not(unix))]
    fn open(_path: &Path) -> Result<Self, Failure> {
        Err(Failure::new(
            Kind::Load,
            "deployed realtime numerical component requires a supported Unix loader",
        ))
    }
    #[cfg(unix)]
    fn open(path: &Path) -> Result<Self, Failure> {
        let path = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| Failure::invalid("NUL in native library path"))?;
        let handle = NonNull::new(unsafe { dlopen(path.as_ptr(), 2) }).ok_or_else(|| {
            let error = unsafe { dlerror() };
            Failure::new(
                Kind::Load,
                if error.is_null() {
                    "native library load failed".into()
                } else {
                    unsafe { CStr::from_ptr(error) }
                        .to_string_lossy()
                        .into_owned()
                },
            )
        })?;
        Ok(Self {
            handle,
            pid: std::process::id(),
        })
    }
    #[cfg(not(unix))]
    fn symbol(&self, _name: &CStr) -> Result<*mut c_void, Failure> {
        Err(Failure::new(
            Kind::Load,
            "native realtime component loader is unavailable",
        ))
    }
    #[cfg(unix)]
    fn symbol(&self, name: &CStr) -> Result<*mut c_void, Failure> {
        if self.pid != std::process::id() {
            return Err(Failure::unknown("native library inherited across fork"));
        }
        unsafe {
            dlerror();
        }
        NonNull::new(unsafe { dlsym(self.handle.as_ptr(), name.as_ptr()) })
            .map(NonNull::as_ptr)
            .ok_or_else(|| {
                Failure::new(
                    Kind::Load,
                    format!("missing native symbol {}", name.to_string_lossy()),
                )
            })
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.pid == std::process::id() {
            unsafe {
                dlclose(self.handle.as_ptr());
            }
        }
    }
}
struct Api {
    _library: Library,
    create_assets: CreateAssets,
    destroy_assets: Destroy,
    create: CreateDetector,
    destroy: DestroyDetector,
    probability: Probability,
    reset: Reset,
    description: String,
}
impl Api {
    fn load(path: &Path) -> Result<Self, Failure> {
        let library = Library::open(path)?;
        // SAFETY: ABI version is checked before calling the remaining exact C
        // signatures. No transmute of Rust types or ownership crosses the ABI.
        unsafe {
            let version: unsafe extern "C" fn() -> u32 =
                std::mem::transmute(library.symbol(c"omni_rt_abi_version")?);
            if version() != 2 {
                return Err(Failure::new(
                    Kind::Load,
                    "unsupported realtime numerical ABI",
                ));
            }
            let describe: unsafe extern "C" fn() -> *const c_char =
                std::mem::transmute(library.symbol(c"omni_rt_build_description")?);
            let text = describe();
            if text.is_null() {
                return Err(Failure::new(
                    Kind::Load,
                    "native provider omitted build identity",
                ));
            }
            let description = CStr::from_ptr(text).to_string_lossy().into_owned();
            Ok(Self {
                create_assets: std::mem::transmute(library.symbol(c"omni_rt_assets_create")?),
                destroy_assets: std::mem::transmute(library.symbol(c"omni_rt_assets_destroy")?),
                create: std::mem::transmute(library.symbol(c"omni_rt_detector_create")?),
                destroy: std::mem::transmute(library.symbol(c"omni_rt_detector_destroy")?),
                probability: std::mem::transmute(library.symbol(c"omni_rt_probability")?),
                reset: std::mem::transmute(library.symbol(c"omni_rt_reset")?),
                description,
                _library: library,
            })
        }
    }
}
pub(super) struct Assets {
    api: Arc<Api>,
    handle: NonNull<c_void>,
    pid: u32,
}
// SAFETY: ABI assets are immutable owned checkpoint byte strings and library
// paths. Startup-only thread configuration has completed before publication.
// The component ABI promises these assets have no thread affinity and each
// detector owns its recurrent state. Actual detector calls remain serialized.
unsafe impl Send for Assets {}
unsafe impl Sync for Assets {}
fn path(value: &Value, name: &str, required: bool) -> Result<PathBuf, Failure> {
    let text = value.get(name).and_then(Value::as_str).unwrap_or("");
    if text.is_empty() && !required {
        return Ok(PathBuf::new());
    }
    let path = PathBuf::from(text);
    if !path.is_absolute() || !path.is_file() {
        return Err(Failure::new(
            Kind::Load,
            format!("explicit {name} file is required"),
        ));
    }
    Ok(path)
}
fn cpath(path: &Path) -> Result<CString, Failure> {
    CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| Failure::invalid("NUL in native asset path"))
}
fn diagnostic(buffer: &[c_char]) -> String {
    // Buffers are zero-initialized and the ABI always reserves a trailing NUL.
    let bytes = buffer
        .iter()
        .take_while(|c| **c != 0)
        .map(|c| *c as u8)
        .collect::<Vec<_>>();
    String::from_utf8_lossy(&bytes).into_owned()
}
impl Assets {
    pub(super) fn new(value: &Value) -> Result<Arc<Self>, Failure> {
        let object = value
            .as_object()
            .ok_or_else(|| Failure::invalid("native realtime assets must be an object"))?;
        if object.keys().any(|key| {
            !matches!(
                key.as_str(),
                "version"
                    | "library"
                    | "onnxruntime_library"
                    | "ten_vad_library"
                    | "silero_onnx"
                    | "silero_jit"
                    | "torch_threads"
                    | "provider"
            )
        }) || value["version"] != 1
        {
            return Err(Failure::invalid(
                "unsupported native realtime asset manifest",
            ));
        }
        let api = Arc::new(Api::load(&path(value, "library", true)?)?);
        let ort = cpath(&path(value, "onnxruntime_library", true)?)?;
        // A missing TEN library is an actual load failure eligible for the
        // declared auto fallback, not a substitute detector or Python path.
        let ten = cpath(&path(value, "ten_vad_library", false)?)?;
        let onnx = cpath(&path(value, "silero_onnx", true)?)?;
        let jit = cpath(&path(value, "silero_jit", true)?)?;
        if value["torch_threads"].as_u64() != Some(1) {
            return Err(Failure::invalid(
                "native Silero startup must declare torch_threads=1",
            ));
        }
        let mut error = [0; ERROR_BYTES];
        let raw = unsafe {
            (api.create_assets)(
                ort.as_ptr(),
                ten.as_ptr(),
                onnx.as_ptr(),
                jit.as_ptr(),
                1,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let handle =
            NonNull::new(raw).ok_or_else(|| Failure::new(Kind::Load, diagnostic(&error)))?;
        Ok(Arc::new(Self {
            api,
            handle,
            pid: std::process::id(),
        }))
    }
    pub(super) fn description(&self) -> &str {
        &self.api.description
    }
    pub(super) fn detector(
        self: &Arc<Self>,
        backend: u32,
        threshold: f64,
    ) -> Result<Detector, Failure> {
        self.check()?;
        let mut kind = 0;
        let mut error = [0; ERROR_BYTES];
        let raw = unsafe {
            (self.api.create)(
                self.handle.as_ptr(),
                backend,
                threshold as f32,
                &mut kind,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let handle = NonNull::new(raw).ok_or_else(|| {
            if kind == 5 {
                return Failure::unknown(diagnostic(&error));
            }
            Failure::new(
                match kind {
                    1 => Kind::Load,
                    3 => Kind::Invalid,
                    4 => Kind::Assertion,
                    _ => Kind::Runtime,
                },
                diagnostic(&error),
            )
        })?;
        Ok(Detector {
            assets: self.clone(),
            handle: Some(handle),
            thread: std::thread::current().id(),
            open_failure: if kind == 5 {
                Some(Failure::unknown(diagnostic(&error)))
            } else {
                None
            },
        })
    }
    fn check(&self) -> Result<(), Failure> {
        if self.pid != std::process::id() {
            Err(Failure::unknown(
                "native realtime assets inherited across fork",
            ))
        } else {
            Ok(())
        }
    }
}
impl Drop for Assets {
    fn drop(&mut self) {
        if self.pid == std::process::id() {
            unsafe {
                (self.api.destroy_assets)(self.handle.as_ptr());
            }
        }
    }
}
pub(super) struct Detector {
    assets: Arc<Assets>,
    handle: Option<NonNull<c_void>>,
    thread: std::thread::ThreadId,
    pub(super) open_failure: Option<Failure>,
}
// SAFETY: this is exclusive ownership, not Sync. All operations, reset and
// destruction run serially on the same original instance NativeAffinity. An
// owning handle may move as metadata, but every native dereference first checks
// the original creation thread. Drop never dereferences an unclosed handle.
// This does not assume undocumented TEN cross-thread safety or recast a pointer
// as an integer to bypass Rust's ownership/thread contract.
unsafe impl Send for Detector {}
impl Detector {
    fn check(&self) -> Result<(), Failure> {
        self.assets.check()?;
        if self.thread != std::thread::current().id() {
            return Err(Failure::unknown(
                "native detector left its original compute thread",
            ));
        }
        Ok(())
    }
    pub(super) fn probability(&mut self, bytes: &[u8]) -> Result<f64, Failure> {
        self.check()?;
        let handle = self
            .handle
            .ok_or_else(|| Failure::invalid("native detector already closed"))?;
        let mut error = [0; ERROR_BYTES];
        let mut value = 0.;
        if unsafe {
            (self.assets.api.probability)(
                handle.as_ptr(),
                bytes.as_ptr(),
                bytes.len(),
                &mut value,
                error.as_mut_ptr(),
                error.len(),
            )
        } != 0
        {
            return Err(Failure::new(Kind::Runtime, diagnostic(&error)));
        }
        // Python's ordered min(1,max(0,x)): NaN falls to 0; infinities clamp.
        Ok(if value > 0. {
            if value < 1. {
                value
            } else {
                1.
            }
        } else {
            0.
        })
    }
    pub(super) fn reset(&mut self) -> Result<(), Failure> {
        self.check()?;
        let mut error = [0; ERROR_BYTES];
        let handle = self
            .handle
            .ok_or_else(|| Failure::invalid("native detector already closed"))?;
        if unsafe { (self.assets.api.reset)(handle.as_ptr(), error.as_mut_ptr(), error.len()) } != 0
        {
            return Err(Failure::new(Kind::Runtime, diagnostic(&error)));
        }
        Ok(())
    }
    pub(super) fn close(&mut self) -> Result<(), Failure> {
        self.check()?;
        if let Some(handle) = self.handle {
            let mut error = [0; ERROR_BYTES];
            if unsafe {
                (self.assets.api.destroy)(handle.as_ptr(), error.as_mut_ptr(), error.len())
            } != 0
            {
                return Err(Failure::unknown(diagnostic(&error)));
            }
            self.handle = None;
        }
        Ok(())
    }
}
impl Drop for Detector {
    fn drop(&mut self) {
        // Normal ownership only drops a successfully closed handle. A physical
        // Unknown must stay in the original instance/root, never arrive here.
        if self.handle.is_some() {
            eprintln!("native realtime invariant: detector dropped before confirmed close");
        }
    }
}
