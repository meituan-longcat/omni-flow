//! Versioned, retained native service calls across extension-library boundaries.
//! Only a C function table, borrowed bytes and an opaque context cross the ABI.
//! Rust Arc, Vec, trait objects and futures never cross a dynamic-library ABI.
//! Dropping an observer does not cancel a submitted operation or release its
//! provider; the exactly-once terminal callback owns the provider until drain.
use crate::promise::{promise, Promise, Resolver};
use std::{any::Any, ffi::c_void, future::Future, pin::Pin, sync::Arc};

const VERSION: u32 = 2;
const MAX_BYTES: usize = crate::DEFAULT_MAX_FRAME_BYTES;
pub const CAPSULE_NAME: &std::ffi::CStr = c"omni.python_rust_bridge.native_service.v2";
pub type ServiceFuture = Pin<Box<dyn Future<Output = Vec<u8>> + Send>>;
/// Effects of the actual provider and every service it can invoke. This is a
/// reviewed implementation contract, not a claim inferred from a capsule name.
/// Providers with mutable routing must include all reachable implementations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionContract(u32);
impl ExecutionContract {
    pub const NATIVE: Self = Self(0);
    pub const UNVERIFIED: Self = Self(1);
    pub const PYTHON_RUNTIME: Self = Self(2);
    pub const MODEL_COMPUTE: Self = Self(4);
    pub fn union(self, other: Self) -> Self { Self(self.0 | other.0) }
    pub fn require_native_framework(self, boundary: &str, allow_model_compute: bool) -> Result<(), String> {
        let allowed = if allow_model_compute { Self::MODEL_COMPUTE.0 } else { 0 };
        if self.0 & !allowed != 0 {
            return Err(format!("{boundary}: service execution contract {:#x} permits unverified or Python runtime execution; a verified native implementation is required", self.0));
        }
        Ok(())
    }
}
pub trait Service: Send + Sync + 'static {
    /// Default deny: exporting a C ABI alone does not make a provider native.
    fn execution_contract(&self) -> ExecutionContract { ExecutionContract::UNVERIFIED }
    /// Provider-owned execution contract; callers cannot declare an unknown
    /// service's business code nonblocking on its behalf.
    fn nonblocking_future(&self)->bool {false}
    fn call(&self, request: Vec<u8>) -> ServiceFuture;
    /// Optional direct callback completion for strictly nonblocking native
    /// providers, avoiding an intermediate worker-queued `ServiceFuture` task.
    fn submit_direct(
        &self,
        request: Vec<u8>,
        complete: Box<dyn FnOnce(Vec<u8>) + Send>,
    ) -> Result<(), (Vec<u8>, Box<dyn FnOnce(Vec<u8>) + Send>)> {
        Err((request, complete))
    }
    /// Optional transport metadata capability. No second call or provider-local
    /// sequence is needed: the caller passes its already validated frame.
    fn supports_framed(&self) -> bool { false }
    fn call_framed(&self, _frame: FrameV1, request: Vec<u8>) -> ServiceFuture {
        self.call(request)
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bytes { data: *const u8, len: usize }
impl Bytes {
    fn new(value: &[u8]) -> Self { Self {data:value.as_ptr(),len:value.len()} }
    unsafe fn copy(self) -> Result<Vec<u8>, String> {
        if self.len > MAX_BYTES || (self.len != 0 && self.data.is_null()) {
            return Err("invalid native service frame".into());
        }
        if self.len == 0 { return Ok(Vec::new()); }
        Ok(unsafe {std::slice::from_raw_parts(self.data,self.len)}.to_vec())
    }
}
type Reply = unsafe extern "C" fn(*mut c_void, u32, Bytes);
type Retain = unsafe extern "C" fn(*const c_void);
type Submit = unsafe extern "C" fn(*const c_void, Bytes, Reply, *mut c_void);
type SubmitFramed = unsafe extern "C" fn(*const c_void, *const FrameV1, Bytes, Reply, *mut c_void);
const FRAMED_MAGIC: u64 = 0x4f4d_4e49_4652_4d31;
/// Additive framed capability; the bytes payload retains its full original
/// MAX_BYTES allowance. Metadata is borrowed only during the C submission.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameV1 {
    version: u32, size: u32, flags: u32,
    pub protocol: u32,
    pub sequence: u64,
    pub max_payload_bytes: u64,
}
impl FrameV1 {
    pub fn new(protocol: u32, sequence: u64, max_payload_bytes: usize) -> Result<Self,String> {
        let frame = Self { version:1,size:std::mem::size_of::<Self>() as u32,
            flags:0,protocol,sequence,max_payload_bytes:max_payload_bytes as u64 };
        frame.validate()?; Ok(frame)
    }
    fn validate(&self) -> Result<(),String> {
        if self.version!=1 || self.size!=std::mem::size_of::<Self>() as u32 || self.flags!=0
            || self.protocol==0 || self.sequence==0 || self.max_payload_bytes==0
            || self.max_payload_bytes>MAX_BYTES as u64 {
            return Err("unsupported native service framed metadata".into());
        }
        Ok(())
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
struct FramedV1 { magic:u64, version:u32, size:u32, flags:u64, submit:Option<SubmitFramed> }
#[repr(C)]
#[derive(Clone, Copy)]
struct Prefix { version:u32, size:u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ServiceV2 {
    version: u32,
    size: u32,
    pid: u32,
    execution: u32,
    context: *const c_void,
    retain: Option<Retain>,
    release: Option<Retain>,
    submit: Option<Submit>,
}
type SubmitDomain = unsafe extern "C" fn(*const c_void, *const crate::execution_domain::DomainV2, Bytes, Reply, *mut c_void);
#[repr(C)]
#[derive(Clone,Copy)]
struct DomainCallsV2 {version:u32,size:u32,submit:Option<SubmitDomain>}
struct Host { pid: u32, service: Arc<dyn Service> }
/// ServiceV2 remains an unchanged C prefix. Old consumers read only that
/// prefix; only providers advertising the full size expose the optional tail.
#[repr(C)]
pub struct ExportedService(ServiceV2, FramedV1, DomainCallsV2);
// All context access goes through the provider's thread-safe C functions.
unsafe impl Send for ExportedService {}
unsafe impl Sync for ExportedService {}
impl ExportedService {
    pub fn new(service: Arc<dyn Service>) -> Self {
        let execution=service.execution_contract().0;
        let framed=service.supports_framed();
        let context=Arc::into_raw(Arc::new(Host {pid:std::process::id(),service})).cast();
        Self(ServiceV2 {version:VERSION,size:std::mem::size_of::<Self>() as u32,
            pid:std::process::id(),execution,context,retain:Some(retain),release:Some(release),submit:Some(submit)},
            FramedV1 {magic:FRAMED_MAGIC,version:1,size:std::mem::size_of::<FramedV1>() as u32,flags:0,
                submit:framed.then_some(submit_framed)},
            DomainCallsV2 {version:2,size:std::mem::size_of::<DomainCallsV2>() as u32,submit:Some(submit_domain)})
    }
    pub fn table(&self) -> &ServiceV2 {&self.0}
}
impl Drop for ExportedService {fn drop(&mut self) {unsafe {(self.0.release.unwrap())(self.0.context)}}}
unsafe extern "C" fn retain(context:*const c_void) {
    unsafe {Arc::increment_strong_count(context.cast::<Host>());}
}
unsafe extern "C" fn release(context:*const c_void) {
    if unsafe {&*context.cast::<Host>()}.pid != std::process::id() { return; }
    // Destructors may fail internally; no Rust unwind may cross the C ABI.
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(unsafe {Arc::from_raw(context.cast::<Host>())});
    }));
}
struct ReplyOwner {reply:Reply, context:*mut c_void, sent:bool}
// Exclusive transfer of a consumer-owned terminal callback, never dereferenced
// on this side of the ABI. The consumer supplies a Send + Sync-safe callback.
unsafe impl Send for ReplyOwner {}
impl ReplyOwner {
    fn send(mut self, status:u32, value:&[u8]) {
        self.sent=true;
        unsafe {(self.reply)(self.context,status,Bytes::new(value))};
    }
}
impl Drop for ReplyOwner {
    fn drop(&mut self) {
        if !self.sent {unsafe {(self.reply)(self.context,1,Bytes::new(b"native service operation stopped"))};}
    }
}
unsafe extern "C" fn submit(context:*const c_void, request:Bytes, reply:Reply, response:*mut c_void) {
    let reply=ReplyOwner {reply,context:response,sent:false};
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let host=unsafe {&*context.cast::<Host>()};
        if host.pid != std::process::id() {
            reply.send(1,b"native service inherited across fork");return;
        }
        let request=match unsafe {request.copy()} {
            Ok(request)=>request,Err(error)=>{reply.send(1,error.as_bytes());return;}
        };
        let service=host.service.clone();
        let eager = service.nonblocking_future()
            && service.execution_contract().require_native_framework("service_abi eager poll", false).is_ok();
        let _scope=crate::execution_domain::ExecutionDomain::enter(None);
        if eager {
            let direct = Box::new(move |response: Vec<u8>| {
                if response.len() > MAX_BYTES {
                    reply.send(1, b"native service response exceeds limit");
                } else {
                    reply.send(0, &response);
                }
            });
            let (request, direct) = match service.submit_direct(request, direct) {
                Ok(()) => return,
                Err(fallback) => fallback,
            };
            let operation = async move {
                let response = service.call(request).await;
                direct(response);
            };
            crate::task::Task::spawn(operation);
        } else {
            let operation = async move {
                let response=service.call(request).await;
                if response.len()>MAX_BYTES {reply.send(1,b"native service response exceeds limit");}
                else {reply.send(0,&response);}
            };
            crate::task::Task::spawn_background(operation);
        }
    }));
}

unsafe extern "C" fn submit_domain(context:*const c_void,domain:*const crate::execution_domain::DomainV2,
    request:Bytes,reply:Reply,response:*mut c_void) {
    let reply=ReplyOwner {reply,context:response,sent:false};
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let host=unsafe {&*context.cast::<Host>()};
        if host.pid!=std::process::id(){reply.send(1,b"native service inherited across fork");return;}
        let domain=match unsafe {crate::execution_domain::ExecutionDomain::import(domain)} {
            Ok(domain)=>domain,Err(error)=>{reply.send(1,error.as_bytes());return;}
        };
        let request=match unsafe {request.copy()} {Ok(request)=>request,Err(error)=>{reply.send(1,error.as_bytes());return;}};
        let service=host.service.clone();
        let domain=domain.with_nonblocking_poll(service.nonblocking_future());
        let _scope=crate::execution_domain::ExecutionDomain::enter(Some(domain));
        let _=crate::task::Task::try_spawn_in_domain(async move {
            let response=service.call(request).await;
            if response.len()>MAX_BYTES {reply.send(1,b"native service response exceeds limit");}else{reply.send(0,&response);}
        });
    }));
}

unsafe extern "C" fn submit_framed(context:*const c_void, frame:*const FrameV1,
    request:Bytes, reply:Reply, response:*mut c_void) {
    let reply=ReplyOwner {reply,context:response,sent:false};
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let host=unsafe {&*context.cast::<Host>()};
        if host.pid!=std::process::id() {reply.send(1,b"native service inherited across fork");return;}
        if frame.is_null() || (frame as usize)%std::mem::align_of::<FrameV1>()!=0 {
            reply.send(1,b"invalid native service framed pointer");return;
        }
        // Caller guarantees a live complete FrameV1 for this C call only.
        let frame=unsafe {*frame};
        if let Err(error)=frame.validate() {reply.send(1,error.as_bytes());return;}
        if request.len>frame.max_payload_bytes as usize {
            reply.send(1,b"native service framed request exceeds limit");return;
        }
        let request=match unsafe {request.copy()} {
            Ok(value)=>value,Err(error)=>{reply.send(1,error.as_bytes());return;}
        };
        let service=host.service.clone();
        let _scope=crate::execution_domain::ExecutionDomain::enter(None);
        crate::task::Task::spawn_background(async move {
            let response=service.call_framed(frame,request).await;
            if response.len()>frame.max_payload_bytes as usize {
                reply.send(1,b"native service framed response exceeds limit");
            } else {reply.send(0,&response);}
        });
    }));
}

pub struct NativeService {
    api:ServiceV2,
    framed:Option<SubmitFramed>,
    domain:Option<SubmitDomain>,
    pid:u32,
    // The importer retains the provider library/capsule for all callbacks.
    _library:Arc<dyn Any+Send+Sync>,
    native_only:Option<bool>,
}
unsafe impl Send for NativeService {}
unsafe impl Sync for NativeService {}
impl NativeService {
    /// # Safety
    /// `api` must point to a live aligned C allocation containing at least a
    /// Prefix, and the full number of bytes claimed by its size. A size check
    /// cannot establish foreign allocation validity. The retained library must
    /// keep all callbacks loaded; callbacks obey exactly-once completion.
    pub unsafe fn import_raw(api:*const ServiceV2, library:Arc<dyn Any+Send+Sync>) -> Result<Arc<Self>,String> {
        if api.is_null() || (api as usize)%std::mem::align_of::<ServiceV2>()!=0 {
            return Err("invalid native service ABI pointer".into());
        }
        let prefix=unsafe {std::ptr::read(api.cast::<Prefix>())};
        if prefix.version!=VERSION || prefix.size<std::mem::size_of::<ServiceV2>() as u32 {
            return Err("unsupported native service ABI".into());
        }
        let table=unsafe {std::ptr::read(api)};
        if table.pid!=std::process::id() || table.context.is_null()
            || table.retain.is_none() || table.release.is_none() || table.submit.is_none() {
            return Err("invalid native service ABI owner or callbacks".into());
        }
        let framed=if prefix.size==std::mem::size_of::<ServiceV2>() as u32 {None} else {
            if prefix.size<std::mem::offset_of!(ExportedService,2) as u32 {
                return Err("truncated native service ABI extension".into());
            }
            // ExportedService is repr(C); offset_of includes any tail padding.
            let tail=unsafe {std::ptr::read(api.cast::<u8>()
                .add(std::mem::offset_of!(ExportedService,1)).cast::<FramedV1>())};
            if tail.magic!=FRAMED_MAGIC || tail.version!=1 || tail.flags!=0
                || tail.size!=std::mem::size_of::<FramedV1>() as u32 {
                return Err("unsupported native service framed ABI extension".into());
            }
            tail.submit
        };
        let domain=if prefix.size>=std::mem::size_of::<ExportedService>() as u32 {
            let tail=unsafe {std::ptr::read(api.cast::<u8>().add(std::mem::offset_of!(ExportedService,2)).cast::<DomainCallsV2>())};
            if tail.version!=2 || tail.size!=std::mem::size_of::<DomainCallsV2>() as u32 || tail.submit.is_none() {
                return Err("unsupported business domain service ABI".into());
            }
            tail.submit
        } else {None};
        unsafe {(table.retain.unwrap())(table.context)};
        Ok(Arc::new(Self {api:table,framed,domain,pid:std::process::id(),_library:library,native_only:None}))
    }
    /// # Safety
    /// Same foreign allocation and lifetime contract as import_raw. If the
    /// table advertises an extension, that tail must actually exist after api.
    pub unsafe fn import(api:&ServiceV2, library:Arc<dyn Any+Send+Sync>) -> Result<Arc<Self>,String> {
        unsafe {Self::import_raw(api,library)}
    }
    pub fn require_framed(&self, boundary:&str)->Result<(),String> {
        if self.pid!=std::process::id() {return Err("native service inherited across fork".into());}
        if self.framed.is_none() {return Err(format!("{boundary}: native service lacks framed-v1 capability"));}
        Ok(())
    }
    pub fn execution_contract(&self) -> ExecutionContract { ExecutionContract(self.api.execution) }
    pub fn require_native_framework(&self, boundary:&str, allow_model_compute:bool)->Result<(),String> {
        self.execution_contract().require_native_framework(boundary,allow_model_compute)
    }
    /// Keep the same provider and lifetime; add a consumer-side execution gate.
    /// No work is submitted by either validation or retaining this handle.
    pub fn native_only(self:&Arc<Self>, boundary:&str, allow_model_compute:bool)->Result<Arc<Self>,String> {
        if self.pid!=std::process::id() {return Err("native service inherited across fork".into());}
        self.require_native_framework(boundary,allow_model_compute)?;
        unsafe {(self.api.retain.unwrap())(self.api.context)};
        Ok(Arc::new(Self {api:self.api,framed:self.framed,domain:self.domain,pid:self.pid,_library:self._library.clone(),native_only:Some(allow_model_compute)}))
    }
    pub fn require_execution_domain(&self)->Result<(),String> {
        if self.domain.is_none(){return Err("native service lacks business execution domain capability".into());}
        Ok(())
    }
    /// Only business protocol calls use this path. Ordinary MM/control services
    /// retain their independent continuation/IO execution and physical fences.
    pub fn call_in_domain(self:&Arc<Self>,request:&[u8])->Promise<Result<Vec<u8>,String>> {
        let Some(domain)=crate::execution_domain::ExecutionDomain::current() else{return self.call(request)};
        let (resolve,result)=promise();
        let validation=self.require_execution_domain().and_then(|()| {
            if self.pid!=std::process::id() || request.len()>MAX_BYTES {return Err("invalid native business service request".into());}
            if let Some(allow)=self.native_only {self.require_native_framework("native business service call",allow)?;}
            Ok(())
        });
        if let Err(error)=validation {resolve.resolve(Err(error));return result;}
        let domain=crate::execution_domain::ExportedDomain::new(domain);
        let completion=Box::into_raw(Box::new(Completion {resolve,_owner:self.clone()})).cast();
        unsafe {(self.domain.unwrap())(self.api.context,domain.table(),Bytes::new(request),complete,completion)};
        result
    }
    pub fn call(self:&Arc<Self>,request:&[u8])->Promise<Result<Vec<u8>,String>> {
        self.submit_request(None,request)
    }
    pub fn call_framed(self:&Arc<Self>,frame:FrameV1,request:&[u8])->Promise<Result<Vec<u8>,String>> {
        self.submit_request(Some(frame),request)
    }
    fn submit_request(self:&Arc<Self>,frame:Option<FrameV1>,request:&[u8])->Promise<Result<Vec<u8>,String>> {
        let (resolve,result)=promise();
        if let Some(frame)=frame {
            if let Err(error)=self.require_framed("native service call").and_then(|()|frame.validate()) {
                resolve.resolve(Err(error));return result;
            }
            if request.len()>frame.max_payload_bytes as usize {
                resolve.resolve(Err("native service framed request exceeds limit".into()));return result;
            }
        }
        if self.pid!=std::process::id() {
            resolve.resolve(Err(format!("native service fork boundary: owner PID {} current PID {}",self.pid,std::process::id())));
            return result;
        }
        if let Some(allow_model_compute)=self.native_only {
            if let Err(error)=self.require_native_framework("native service call",allow_model_compute) {
                resolve.resolve(Err(error));return result;
            }
        }
        if request.len()>MAX_BYTES {
            resolve.resolve(Err(format!("native service request frame exceeds limit: {} > {} bytes",request.len(),MAX_BYTES)));
            return result;
        }
        let completion=Box::new(Completion {resolve,_owner:self.clone()});
        let completion=Box::into_raw(completion).cast();
        unsafe {match frame {
            Some(frame)=>(self.framed.unwrap())(self.api.context,&frame,Bytes::new(request),complete,completion),
            None=>(self.api.submit.unwrap())(self.api.context,Bytes::new(request),complete,completion),
        }};
        result
    }
}
impl Drop for NativeService {
    fn drop(&mut self) {
        // Child processes must not enter an inherited provider or its locks.
        if self.pid==std::process::id() {unsafe {(self.api.release.unwrap())(self.api.context)}}
    }
}
struct Completion {resolve:Resolver<Result<Vec<u8>,String>>,_owner:Arc<NativeService>}
unsafe extern "C" fn complete(context:*mut c_void,status:u32,value:Bytes) {
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let completion=unsafe {Box::from_raw(context.cast::<Completion>())};
        let result=unsafe {value.copy()}.and_then(|value| {
            if status==0 {Ok(value)} else {Err(String::from_utf8_lossy(&value).into_owned())}
        });
        completion.resolve.resolve(result);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{atomic::{AtomicUsize,Ordering},Mutex};
    struct Echo {calls:Arc<AtomicUsize>}
    impl Service for Echo {
        fn call(&self, request:Vec<u8>)->ServiceFuture {
            self.calls.fetch_add(1,Ordering::SeqCst);
            Box::pin(async move {request})
        }
    }
    #[test]
    fn retained_service_preserves_identity_and_rejects_wrong_version() {
        let calls=Arc::new(AtomicUsize::new(0));
        let exported=ExportedService::new(Arc::new(Echo {calls:calls.clone()}));
        let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let mut wrong=*exported.table();wrong.version=VERSION+1;
        assert!(unsafe {NativeService::import(&wrong,Arc::new(()))}.is_err());
        drop(exported);
        for _ in 0..32 {assert_eq!(imported.call(b"original owner").blocking_wait().unwrap().unwrap(),b"original owner");}
        assert_eq!(calls.load(Ordering::SeqCst),32);
    }
    #[test]
    fn media_frame_larger_than_old_limit_retains_exact_bytes() {
        let calls=Arc::new(AtomicUsize::new(0));
        let exported=ExportedService::new(Arc::new(Echo {calls:calls.clone()}));
        let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let payload=(0..24*1024*1024).map(|i|(i%251) as u8).collect::<Vec<_>>();
        let response=imported.call(&payload).blocking_wait().unwrap().unwrap();
        assert_eq!(response,payload);
        assert_eq!(calls.load(Ordering::SeqCst),1);
        // Foreign length validation precedes any read of the supplied pointer.
        let byte=0;
        assert!(unsafe {Bytes {data:&byte,len:MAX_BYTES+1}.copy()}.is_err());
    }
    struct Declared {effects:ExecutionContract,calls:Arc<AtomicUsize>}
    impl Service for Declared {
        fn execution_contract(&self)->ExecutionContract {self.effects}
        fn call(&self,request:Vec<u8>)->ServiceFuture {
            self.calls.fetch_add(1,Ordering::SeqCst);Box::pin(async move {request})
        }
    }
    #[test]
    fn native_policy_rejects_unverified_and_python_before_submission() {
        for effects in [ExecutionContract::UNVERIFIED,ExecutionContract::PYTHON_RUNTIME,
            ExecutionContract::NATIVE.union(ExecutionContract::PYTHON_RUNTIME),ExecutionContract(8)] {
            let calls=Arc::new(AtomicUsize::new(0));
            let exported=ExportedService::new(Arc::new(Declared {effects,calls:calls.clone()}));
            let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
            assert!(imported.native_only("Entry",false).is_err());
            assert!(imported.native_only("generate",true).is_err());
            assert_eq!(calls.load(Ordering::SeqCst),0);
        }
    }
    #[test]
    fn numerical_exception_is_explicit_and_does_not_admit_runtime_callbacks() {
        let calls=Arc::new(AtomicUsize::new(0));
        let exported=ExportedService::new(Arc::new(Declared {
            effects:ExecutionContract::MODEL_COMPUTE,calls:calls.clone()}));
        let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        assert!(imported.native_only("Entry realtime",false).is_err());
        let compute=imported.native_only("SGLang numerical boundary",true).unwrap();
        drop(imported);drop(exported);
        assert_eq!(compute.call(b"numeric").blocking_wait().unwrap().unwrap(),b"numeric");
        assert_eq!(calls.load(Ordering::SeqCst),1);
        assert!(ExecutionContract::MODEL_COMPUTE.union(ExecutionContract::PYTHON_RUNTIME)
            .require_native_framework("compute",true).is_err());
    }
    #[test]
    fn native_policy_retains_same_provider_and_rechecks_execution_at_call() {
        let calls=Arc::new(AtomicUsize::new(0));
        let exported=ExportedService::new(Arc::new(Declared {
            effects:ExecutionContract::NATIVE,calls:calls.clone()}));
        let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let strict=imported.native_only("Entry",false).unwrap();
        let mut malformed=imported.native_only("Entry",false).unwrap();
        drop(imported);drop(exported);
        assert_eq!(strict.call(b"native").blocking_wait().unwrap().unwrap(),b"native");
        // This handle has never submitted; no terminal callback holds a clone.
        Arc::get_mut(&mut malformed).unwrap().api.execution=ExecutionContract::PYTHON_RUNTIME.0;
        assert!(malformed.call(b"reject").blocking_wait().unwrap().is_err());
        assert_eq!(calls.load(Ordering::SeqCst),1);
    }
    struct Pending {gate:Mutex<Option<Promise<()>>>,completed:Arc<AtomicUsize>}
    impl Service for Pending {
        fn call(&self,request:Vec<u8>)->ServiceFuture {
            let gate=self.gate.lock().unwrap().take().unwrap();let completed=self.completed.clone();
            Box::pin(async move {gate.await;completed.fetch_add(1,Ordering::SeqCst);request})
        }
    }
    #[test]
    fn abandoned_observer_keeps_submitted_operation_and_provider_alive() {
        let (release,gate)=promise();let completed=Arc::new(AtomicUsize::new(0));
        let provider=Arc::new(Pending {gate:Mutex::new(Some(gate)),completed:completed.clone()});
        let weak=Arc::downgrade(&provider);
        let exported=ExportedService::new(provider.clone());
        let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let pending=imported.call(b"accepted");drop(pending);drop(imported);drop(exported);drop(provider);
        assert!(weak.upgrade().is_some());
        release.resolve(());
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(3);
        while weak.upgrade().is_some() && std::time::Instant::now()<deadline {std::thread::yield_now();}
        assert!(weak.upgrade().is_none());assert_eq!(completed.load(Ordering::SeqCst),1);
    }
    struct Panics;
    impl Service for Panics {fn call(&self,_:Vec<u8>)->ServiceFuture {Box::pin(async {panic!("service panic")})}}
    #[test]
    fn native_panic_settles_the_original_observer() {
        let exported=ExportedService::new(Arc::new(Panics));
        let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        assert!(imported.call(b"request").blocking_wait().unwrap().is_err());
    }
    struct FramedEcho {calls:Arc<AtomicUsize>,seen:Arc<Mutex<Vec<FrameV1>>>}
    impl Service for FramedEcho {
        fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
        fn supports_framed(&self)->bool {true}
        fn call(&self,request:Vec<u8>)->ServiceFuture {Box::pin(async move {request})}
        fn call_framed(&self,frame:FrameV1,request:Vec<u8>)->ServiceFuture {
            self.calls.fetch_add(1,Ordering::SeqCst);
            self.seen.lock().unwrap().push(frame);
            Box::pin(async move {request})
        }
    }
    #[test]
    fn framed_extension_keeps_original_limit_and_single_original_sequence() {
        let calls=Arc::new(AtomicUsize::new(0));let seen=Arc::new(Mutex::new(Vec::new()));
        let provider=Arc::new(FramedEcho {calls:calls.clone(),seen:seen.clone()});
        let exported=ExportedService::new(provider.clone());
        let imported=unsafe {NativeService::import_raw(exported.table(),Arc::new(()))}.unwrap();
        let strict=imported.native_only("framed compute",false).unwrap();
        strict.require_framed("framed compute").unwrap();
        drop(imported);drop(exported);drop(provider);
        // Metadata must not consume any of the original payload budget.
        let payload=vec![73;MAX_BYTES];let frame=FrameV1::new(1,91,MAX_BYTES).unwrap();
        assert_eq!(strict.call_framed(frame,&payload).blocking_wait().unwrap().unwrap(),payload);
        assert_eq!(*seen.lock().unwrap(),vec![frame]);assert_eq!(calls.load(Ordering::SeqCst),1);
        assert_eq!(strict.call(b"ordinary old consumer").blocking_wait().unwrap().unwrap(),b"ordinary old consumer");
    }
    #[test]
    fn byte_only_old_provider_is_safe_but_cannot_enter_framed_worker() {
        // Exact old C allocation, with non-null pointer fields as before. It
        // has no hidden tail; importing must never read beyond this prefix.
        #[repr(C)]
        struct OldV2 {version:u32,size:u32,pid:u32,execution:u32,context:*const c_void,
            retain:Retain,release:Retain,submit:Submit}
        assert_eq!(std::mem::size_of::<OldV2>(),std::mem::size_of::<ServiceV2>());
        let calls=Arc::new(AtomicUsize::new(0));
        let exported=ExportedService::new(Arc::new(Echo {calls:calls.clone()}));
        let api=exported.table();
        let old=OldV2 {version:api.version,size:std::mem::size_of::<OldV2>() as u32,pid:api.pid,execution:api.execution,context:api.context,
            retain:api.retain.unwrap(),release:api.release.unwrap(),submit:api.submit.unwrap()};
        let imported=unsafe {NativeService::import_raw((&old as *const OldV2).cast(),Arc::new(()))}.unwrap();
        drop(exported);
        assert_eq!(imported.call(b"old base").blocking_wait().unwrap().unwrap(),b"old base");
        assert!(imported.require_framed("worker startup").unwrap_err().contains("lacks framed-v1"));
        assert!(imported.call_framed(FrameV1::new(1,1,MAX_BYTES).unwrap(),b"reject")
            .blocking_wait().unwrap().is_err());
        assert_eq!(calls.load(Ordering::SeqCst),1);
    }
    #[test]
    fn malformed_base_and_optional_tail_reject_before_any_submission() {
        let calls=Arc::new(AtomicUsize::new(0));let seen=Arc::new(Mutex::new(Vec::new()));
        let exported=ExportedService::new(Arc::new(FramedEcho {calls:calls.clone(),seen}));
        let import=|api:*const ServiceV2|unsafe {NativeService::import_raw(api,Arc::new(()))};
        assert!(import(std::ptr::null()).is_err());
        assert!(import(1usize as *const ServiceV2).is_err());
        let prefix=Prefix {version:VERSION,size:std::mem::size_of::<Prefix>() as u32};
        assert!(import((&prefix as *const Prefix).cast()).is_err());
        for which in 0..8 {
            let mut bad=ExportedService(exported.0,exported.1,exported.2);
            match which {0=>bad.0.size=std::mem::size_of::<ServiceV2>() as u32+1,
                1=>bad.0.context=std::ptr::null(),2=>bad.0.submit=None,
                3=>bad.0.retain=None,4=>bad.1.version+=1,5=>bad.1.flags=1,
                6=>bad.1.magic=0,_=>bad.2.submit=None}
            assert!(import(&bad.0).is_err());
            // Borrowed test table does not own a second provider reference.
            std::mem::forget(bad);
        }
        let imported=import(exported.table()).unwrap();
        for which in 0..5 {
            let mut bad=FrameV1::new(1,1,MAX_BYTES).unwrap();
            match which {0=>bad.flags=1,1=>bad.version=2,2=>bad.size=0,
                3=>bad.sequence=0,_=>bad.max_payload_bytes=MAX_BYTES as u64+1}
            assert!(imported.call_framed(bad,b"no effects").blocking_wait().unwrap().is_err());
        }
        assert!(imported.call_framed(FrameV1::new(1,1,1).unwrap(),b"too large").blocking_wait().unwrap().is_err());
        assert_eq!(calls.load(Ordering::SeqCst),0);
    }
    struct PendingFramed {gate:Mutex<Option<Promise<()>>>,completed:Arc<AtomicUsize>}
    impl Service for PendingFramed {
        fn supports_framed(&self)->bool {true}
        fn call(&self,_:Vec<u8>)->ServiceFuture {panic!("framed provider used byte-only entry")}
        fn call_framed(&self,frame:FrameV1,request:Vec<u8>)->ServiceFuture {
            assert_eq!(frame.sequence,17);
            let gate=self.gate.lock().unwrap().take().unwrap();let completed=self.completed.clone();
            Box::pin(async move {gate.await;completed.fetch_add(1,Ordering::SeqCst);request})
        }
    }
    #[test]
    fn framed_observer_drop_retains_same_provider_until_actual_callback() {
        let (release,gate)=promise();let completed=Arc::new(AtomicUsize::new(0));
        let provider=Arc::new(PendingFramed {gate:Mutex::new(Some(gate)),completed:completed.clone()});
        let weak=Arc::downgrade(&provider);let exported=ExportedService::new(provider.clone());
        let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let pending=imported.call_framed(FrameV1::new(1,17,MAX_BYTES).unwrap(),b"accepted");
        drop(pending);drop(imported);drop(exported);drop(provider);
        assert!(weak.upgrade().is_some());release.resolve(());
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(3);
        while weak.upgrade().is_some() && std::time::Instant::now()<deadline {std::thread::yield_now();}
        assert!(weak.upgrade().is_none());assert_eq!(completed.load(Ordering::SeqCst),1);
    }

}
