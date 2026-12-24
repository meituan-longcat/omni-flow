//! Test-only external Compute producer, independent of the production CUDA API.
//! A host callback gate makes pending-event/cancel assertions deterministic.
use std::{ffi::{c_void, c_int}, sync::Arc, time::{Duration, Instant}};
use parking_lot::{Mutex, Condvar};
type Handle = *mut c_void;
#[path = "disposable_child.rs"]
mod disposable_child;

/// An intentionally blocked CUDA callback must not share a primary context
/// with unrelated tests doing synchronizing CUDA allocation/free. Run this
/// fault fixture in its own process; keep normal CUDA concurrency tests intact.
/// Test-only deadline/parent-death handling prevents a failed fixture hanging CI.
pub fn isolated(name: &str) -> bool {
    const KEY: &str = "OMNI_DFV2_CUDA_PRODUCER_CHILD";
    if std::env::var(KEY).as_deref() == Ok(name) { return true; }
    let mut child = disposable_child::spawn(std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"]).env(KEY, name)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            assert!(status.success(), "isolated CUDA producer fixture failed: {status}"); return false;
        }
        assert!(Instant::now() < deadline, "isolated CUDA producer fixture timed out");
        std::thread::sleep(Duration::from_millis(10));
    }
}
struct Gate { open: Mutex<bool>, wake: Condvar }
unsafe extern "C" fn blocked(data: Handle) {
    let gate = Box::from_raw(data.cast::<Arc<Gate>>());
    let mut open = gate.open.lock();
    while !*open { gate.wake.wait(&mut open); }
}
macro_rules! functions {
    ($($name:ident : $ty:ty => $symbol:literal),+ $(,)?) => {
        struct Api { library: Handle, $( $name: $ty, )+ }
        impl Api {
            fn new() -> Self {
                unsafe {
                    let library = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                    assert!(!library.is_null(), "real CUDA driver required");
                    $(let symbol = libc::dlsym(library, concat!($symbol,"\0").as_ptr().cast());
                    assert!(!symbol.is_null(), concat!("missing ", $symbol));
                    let $name = std::mem::transmute::<Handle, $ty>(symbol);)+
                    Self { library, $( $name, )+ }
                }
            }
        }
    }
}
functions! {
    init: unsafe extern "C" fn(u32)->c_int => "cuInit",
    retain: unsafe extern "C" fn(*mut Handle,c_int)->c_int => "cuDevicePrimaryCtxRetain",
    release: unsafe extern "C" fn(c_int)->c_int => "cuDevicePrimaryCtxRelease_v2",
    push: unsafe extern "C" fn(Handle)->c_int => "cuCtxPushCurrent_v2",
    pop: unsafe extern "C" fn(*mut Handle)->c_int => "cuCtxPopCurrent_v2",
    create: unsafe extern "C" fn(*mut Handle,u32)->c_int => "cuStreamCreate",
    destroy: unsafe extern "C" fn(Handle)->c_int => "cuStreamDestroy_v2",
    sync: unsafe extern "C" fn(Handle)->c_int => "cuStreamSynchronize",
    fill: unsafe extern "C" fn(u64,u8,usize,Handle)->c_int => "cuMemsetD8Async",
    copy: unsafe extern "C" fn(u64,u64,usize,Handle)->c_int => "cuMemcpyDtoDAsync_v2",
    launch: unsafe extern "C" fn(Handle,unsafe extern "C" fn(Handle),Handle)->c_int => "cuLaunchHostFunc",
}
impl Drop for Api { fn drop(&mut self) { unsafe { libc::dlclose(self.library); } } }
struct Current<'a>(&'a Api);
impl Drop for Current<'_> { fn drop(&mut self) { let mut prior = std::ptr::null_mut(); unsafe { (self.0.pop)(&mut prior); } } }
pub struct Stream { api: Api, context: Handle, pub stream: Handle, ordinal: i32, gates: Vec<Arc<Gate>> }
impl Stream {
    pub fn new(ordinal: u32) -> Self {
        let api = Api::new(); let mut context = std::ptr::null_mut(); let mut stream = std::ptr::null_mut();
        unsafe {
            assert_eq!((api.init)(0), 0);
            assert_eq!((api.retain)(&mut context, ordinal as i32), 0);
            assert_eq!((api.push)(context), 0);
            let _current = Current(&api); assert_eq!((api.create)(&mut stream, 1), 0);
        }
        Self { api, context, stream, ordinal: ordinal as i32, gates: Vec::new() }
    }
    pub fn block(&mut self) {
        let gate = Arc::new(Gate { open: Mutex::new(false), wake: Condvar::new() });
        self.gates.push(gate.clone());
        let data = Box::into_raw(Box::new(gate)).cast();
        unsafe {
            assert_eq!((self.api.push)(self.context), 0); let _current = Current(&self.api);
            assert_eq!((self.api.launch)(self.stream, blocked, data), 0);
        }
    }
    pub fn open(&self) { for gate in &self.gates { *gate.open.lock() = true; gate.wake.notify_all(); } }
    pub unsafe fn fill(&self, address: u64, value: u8, bytes: usize) {
        assert_eq!((self.api.push)(self.context), 0); let _current = Current(&self.api);
        assert_eq!((self.api.fill)(address, value, bytes, self.stream), 0);
    }
    pub unsafe fn copy(&self,target:u64,source:u64,bytes:usize) {
        assert_eq!((self.api.push)(self.context),0);let _current=Current(&self.api);
        assert_eq!((self.api.copy)(target,source,bytes,self.stream),0);
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        self.open();
        unsafe {
            (self.api.push)(self.context); let _current = Current(&self.api);
            (self.api.sync)(self.stream); (self.api.destroy)(self.stream);
        }
        unsafe { (self.api.release)(self.ordinal); }
    }
}
pub fn ready<T>(mut poll: impl FnMut() -> std::task::Poll<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let std::task::Poll::Ready(value) = poll() { return value; }
        assert!(Instant::now() < deadline, "real producer event did not complete");
        std::thread::sleep(Duration::from_millis(1));
    }
}
