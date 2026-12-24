//! Two-phase owned close participants, shared across runtime components.
//! CF coordinates phases and admission; resource owners implement their own
//! numerical/IO fences. Only versioned C tables and service bytes cross cdylibs.
use crate::{close_service::Close,service_abi::{ExecutionContract,ExportedService,NativeService,Service,ServiceFuture,ServiceV2}};
use pyo3::{prelude::*,exceptions::PyRuntimeError,types::{PyCapsule,PyCapsuleMethods}};
use std::{ffi::c_void,sync::Arc};
const NAME:&std::ffi::CStr=c"omni.close_participant.v1";
const QUIESCE:&[u8]=b"omni.close-participant.quiesce.v1";
const DRAIN:&[u8]=b"omni.close-participant.drain.v1";
/// Producer-local implementation; the trait object never leaves its library.
/// configure is startup-only, admit runs under the coordinator's original
/// admission guard. Neither may wait for IO or execute numerical computation.
pub trait Participant:Send+Sync+'static {
    fn execution_contract(&self)->ExecutionContract;
    fn configure(&self,py:Python<'_>,observer:&Bound<'_,PyAny>,event_loop:&Bound<'_,PyAny>,owner:&Bound<'_,PyAny>)->PyResult<()>;
    fn admit(&self,py:Python<'_>,source:&Bound<'_,PyAny>,value:&Bound<'_,PyAny>)->PyResult<()>;
    fn quiesce(&self)->Close;
    fn drain(&self)->Close;
}
struct Provider(Arc<dyn Participant>);
impl Service for Provider {
    fn execution_contract(&self)->ExecutionContract{self.0.execution_contract()}
    fn call(&self,request:Vec<u8>)->ServiceFuture {
        let action=match request.as_slice(){QUIESCE=>Some(self.0.quiesce()),DRAIN=>Some(self.0.drain()),_=>None};
        Box::pin(async move {
            let result=match action{Some(action)=>action().await,None=>Err("unsupported close participant phase".into())};
            match result{Ok(())=>vec![0],Err(error)=>{let mut reply=vec![1];reply.extend_from_slice(error.as_bytes());reply}}
        })
    }
}
type Configure=unsafe extern "C" fn(*const c_void,*mut pyo3::ffi::PyObject,*mut pyo3::ffi::PyObject,*mut pyo3::ffi::PyObject)->i32;
type Admit=unsafe extern "C" fn(*const c_void,*mut pyo3::ffi::PyObject,*mut pyo3::ffi::PyObject)->i32;
#[repr(C)] #[derive(Clone,Copy)]
struct Abi{version:u32,size:u32,pid:u32,context:*const c_void,service:*const ServiceV2,configure:Option<Configure>,admit:Option<Admit>,claim:Option<unsafe extern "C" fn(*const c_void)->u8>}
struct Host{owner:Arc<dyn Participant>,pid:u32,claimed:std::sync::atomic::AtomicBool}
#[repr(C)] struct Export{abi:Abi,host:Option<Box<Host>>,service:Option<Box<ExportedService>>}
unsafe impl Send for Export{}
impl Drop for Export{fn drop(&mut self){
    if self.abi.pid!=std::process::id(){std::mem::forget(self.host.take());std::mem::forget(self.service.take());}
    else if let Some(service)=self.service.take(){super::service_abi::drop_capsule_service(*service);}
}}
fn restored(body:impl FnOnce(Python<'_>)->PyResult<()>)->i32 {
    if unsafe{pyo3::ffi::PyGILState_Check()}==0{return -1;}
    let py=unsafe{Python::assume_gil_acquired()};
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||body(py)))
        .unwrap_or_else(|_|Err(PyRuntimeError::new_err("close participant synchronous adapter panicked")));
    match result{Ok(())=>0,Err(error)=>{error.restore(py);-1}}
}
// Allocation-free, Python-free registration claim: a physical owner can have
// only one coordinator, even when its capsule is passed to another extension.
unsafe extern "C" fn claim(context:*const c_void)->u8 {
    let host=unsafe{&*context.cast::<Host>()};
    if host.pid!=std::process::id(){return 0;}
    u8::from(host.claimed.compare_exchange(false,true,std::sync::atomic::Ordering::AcqRel,std::sync::atomic::Ordering::Acquire).is_ok())
}
unsafe extern "C" fn configure(context:*const c_void,observer:*mut pyo3::ffi::PyObject,event_loop:*mut pyo3::ffi::PyObject,owner:*mut pyo3::ffi::PyObject)->i32 {
    restored(|py|{let host=unsafe{&*context.cast::<Host>()};check(host.pid)?;
        host.owner.configure(py,&unsafe{Bound::from_borrowed_ptr(py,observer)},&unsafe{Bound::from_borrowed_ptr(py,event_loop)},&unsafe{Bound::from_borrowed_ptr(py,owner)})})
}
unsafe extern "C" fn admit(context:*const c_void,source:*mut pyo3::ffi::PyObject,value:*mut pyo3::ffi::PyObject)->i32 {
    restored(|py|{let host=unsafe{&*context.cast::<Host>()};check(host.pid)?;
        host.owner.admit(py,&unsafe{Bound::from_borrowed_ptr(py,source)},&unsafe{Bound::from_borrowed_ptr(py,value)})})
}
fn check(pid:u32)->PyResult<()>{
    if pid!=std::process::id(){return Err(PyRuntimeError::new_err("close participant inherited across fork"));}
    if unsafe{pyo3::ffi::PyInterpreterState_Get()}!=unsafe{pyo3::ffi::PyInterpreterState_Main()}{return Err(PyRuntimeError::new_err("close participants do not support subinterpreters"));}
    Ok(())
}
pub fn export(py:Python<'_>,owner:Arc<dyn Participant>)->PyResult<Py<PyAny>> {
    check(std::process::id())?;
    let service=Box::new(ExportedService::new(Arc::new(Provider(owner.clone()))));
    let host=Box::new(Host{owner,pid:std::process::id(),claimed:std::sync::atomic::AtomicBool::new(false)});
    let abi=Abi{version:1,size:std::mem::size_of::<Abi>() as u32,pid:host.pid,context:(&*host as *const Host).cast(),service:service.table(),configure:Some(configure),admit:Some(admit),claim:Some(claim)};
    Ok(PyCapsule::new(py,Export{abi,host:Some(host),service:Some(service)},Some(NAME.to_owned()))?.into_any().unbind())
}
pub struct ImportedParticipant{api:Abi,service:Arc<NativeService>,_capsule:Py<PyAny>}
unsafe impl Send for ImportedParticipant{} unsafe impl Sync for ImportedParticipant{}
impl ImportedParticipant{
    pub fn claim(&self)->bool{self.api.pid==std::process::id() && unsafe{(self.api.claim.unwrap())(self.api.context)}==1}
    pub fn same_provider(&self,other:&Self)->bool{self.api.context==other.api.context && self.api.service==other.api.service}
    pub fn import(value:&Bound<'_,PyAny>)->PyResult<Arc<Self>> {
        let capsule=value.downcast::<PyCapsule>()?;
        if capsule.name()?.as_deref()!=Some(NAME)||capsule.pointer().is_null()||(capsule.pointer() as usize)%std::mem::align_of::<Abi>()!=0{return Err(PyRuntimeError::new_err("invalid close participant capsule"));}
        #[repr(C)]struct Prefix{version:u32,size:u32}
        let prefix=unsafe{&*capsule.pointer().cast::<Prefix>()};
        if prefix.version!=1||prefix.size!=std::mem::size_of::<Abi>() as u32{return Err(PyRuntimeError::new_err("unsupported close participant ABI"));}
        let api=unsafe{*capsule.pointer().cast::<Abi>()};check(api.pid)?;
        if api.context.is_null()||api.service.is_null()||api.configure.is_none()||api.admit.is_none()||api.claim.is_none(){return Err(PyRuntimeError::new_err("invalid close participant owner"));}
        let service=unsafe{NativeService::import_raw(api.service,Arc::new(value.clone().unbind()))}.map_err(PyRuntimeError::new_err)?;
        let contract=service.execution_contract();
        // This boundary explicitly permits a bounded Compute migration bridge.
        // It does not weaken strict native MM/transport/framework service binds.
        if contract!=ExecutionContract::NATIVE && contract!=ExecutionContract::MODEL_COMPUTE
            && contract!=ExecutionContract::MODEL_COMPUTE.union(ExecutionContract::PYTHON_RUNTIME) {
            return Err(PyRuntimeError::new_err("close participant has an unverified or unsupported execution contract"));
        }
        Ok(Arc::new(Self{api,service,_capsule:value.clone().unbind()}))
    }
    fn received(&self,py:Python<'_>,status:i32)->PyResult<()> {
        if !unsafe{pyo3::ffi::PyErr_Occurred()}.is_null(){Err(PyErr::fetch(py))}
        else if status==0{Ok(())}else{Err(PyRuntimeError::new_err("close participant adapter returned no error receipt"))}
    }
    pub fn configure(&self,py:Python<'_>,observer:&Bound<'_,PyAny>,event_loop:&Bound<'_,PyAny>,owner:&Bound<'_,PyAny>)->PyResult<()> {
        check(self.api.pid)?;
        self.received(py,unsafe{(self.api.configure.unwrap())(self.api.context,observer.as_ptr(),event_loop.as_ptr(),owner.as_ptr())})
    }
    pub fn admit(&self,py:Python<'_>,source:&Bound<'_,PyAny>,value:&Bound<'_,PyAny>)->PyResult<()> {
        check(self.api.pid)?;
        self.received(py,unsafe{(self.api.admit.unwrap())(self.api.context,source.as_ptr(),value.as_ptr())})
    }
    pub fn quiesce(&self)->Close{self.phase(QUIESCE)}
    pub fn drain(&self)->Close{self.phase(DRAIN)}
    fn phase(&self,request:&'static[u8])->Close{
        let service=self.service.clone();Arc::new(move||{let service=service.clone();Box::pin(async move{
            let reply=service.call(request).await.ok_or("close participant observation stopped")??;
            match reply.as_slice(){[0]=>Ok(()),[1,error @ ..]=>Err(std::str::from_utf8(error).map_err(|e|e.to_string())?.to_owned()),_=>Err("invalid close participant receipt".into())}
        })})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize,Ordering};
    struct Probe {contract:ExecutionContract,calls:Arc<AtomicUsize>}
    impl Participant for Probe {
        fn execution_contract(&self)->ExecutionContract{self.contract}
        fn configure(&self,_:Python<'_>,_:&Bound<'_,PyAny>,_:&Bound<'_,PyAny>,_:&Bound<'_,PyAny>)->PyResult<()>{Ok(())}
        fn admit(&self,_:Python<'_>,_:&Bound<'_,PyAny>,_:&Bound<'_,PyAny>)->PyResult<()>{Ok(())}
        fn quiesce(&self)->Close{Arc::new(||Box::pin(async{Ok(())}))}
        fn drain(&self)->Close{let calls=self.calls.clone();Arc::new(move||{let calls=calls.clone();Box::pin(async move{
            if calls.fetch_add(1,Ordering::SeqCst)==0{Err("physical owner not drained".into())}else{Ok(())}
        })})}
    }
    #[test]
    fn participant_contract_claim_failure_retry_and_provider_lifetime() {
        pyo3::prepare_freethreaded_python();let calls=Arc::new(AtomicUsize::new(0));
        let participant=Python::with_gil(|py| {
            let value=export(py,Arc::new(Probe{contract:ExecutionContract::MODEL_COMPUTE.union(ExecutionContract::PYTHON_RUNTIME),calls:calls.clone()})).unwrap();
            let imported=ImportedParticipant::import(value.bind(py)).unwrap();
            assert!(imported.claim());assert!(!imported.claim());
            assert!(crate::close_service::bind(imported.service.clone()).is_err(),"strict native MM/transport boundary must stay strict");
            imported.configure(py,py.None().bind(py),py.None().bind(py),py.None().bind(py)).unwrap();
            imported
        });
        crate::task::block_on(async {
            participant.quiesce()().await.unwrap();
            assert_eq!(participant.drain()().await.unwrap_err(),"physical owner not drained");
            participant.drain()().await.unwrap();
            assert_eq!(calls.load(Ordering::SeqCst),2);
            let reply=participant.service.call(b"omni.close-participant.unknown").await.unwrap().unwrap();
            assert_eq!(reply[0],1);assert_eq!(calls.load(Ordering::SeqCst),2);
        });
    }
    #[test]
    fn unverified_runtime_only_and_truncated_participants_are_rejected() {
        pyo3::prepare_freethreaded_python();Python::with_gil(|py| {
            for contract in [ExecutionContract::UNVERIFIED,ExecutionContract::PYTHON_RUNTIME] {
                let value=export(py,Arc::new(Probe{contract,calls:Arc::new(AtomicUsize::new(0))})).unwrap();
                assert!(ImportedParticipant::import(value.bind(py)).is_err());
            }
            let value=export(py,Arc::new(Probe{contract:ExecutionContract::NATIVE,calls:Arc::new(AtomicUsize::new(0))})).unwrap();
            let capsule=value.bind(py).downcast::<PyCapsule>().unwrap();
            let mut null_callback=unsafe{*capsule.pointer().cast::<Abi>()};null_callback.admit=None;
            #[repr(transparent)]struct Invalid(Abi);unsafe impl Send for Invalid{}
            let invalid=PyCapsule::new(py,Invalid(null_callback),Some(NAME.to_owned())).unwrap();
            assert!(ImportedParticipant::import(invalid.as_any()).err().unwrap().to_string().contains("invalid close participant owner"));
            #[repr(C)] struct Header{version:u32,size:u32}
            let value=PyCapsule::new(py,Header{version:1,size:8},Some(NAME.to_owned())).unwrap();
            assert!(ImportedParticipant::import(value.as_any()).err().unwrap().to_string().contains("unsupported close participant ABI"));
        });
    }
}
