//! Observe original awaitables on an existing dispatcher across extensions.
//! No new loop, task ledger, executor, or cancellation authority is introduced.
use super::dispatch::DispatchSender;
use crate::promise::{promise,Promise,Resolver};
use pyo3::{prelude::*,exceptions::PyRuntimeError,types::{PyCapsule,PyCapsuleMethods}};
use std::{ffi::c_void,sync::{Arc,Mutex}};
const NAME:&std::ffi::CStr=c"omni.awaitable_observer.v1";
type Invoke=unsafe extern "C" fn(*mut c_void)->*mut pyo3::ffi::PyObject;
type Complete=unsafe extern "C" fn(*mut c_void,*mut pyo3::ffi::PyObject);
type Discard=unsafe extern "C" fn(*mut c_void);
#[repr(C)] #[derive(Clone,Copy)]
struct Abi {version:u32,size:u32,pid:u32,context:*const c_void,
    submit:Option<unsafe extern "C" fn(*const c_void,*mut c_void,Invoke,Complete,Discard)>}
struct Host {sender:DispatchSender,pid:u32}
#[repr(C)] struct Export {abi:Abi,host:Option<Box<Host>>}
unsafe impl Send for Export {}
impl Drop for Export {fn drop(&mut self){if self.abi.pid!=std::process::id(){std::mem::forget(self.host.take());}}}
struct ForeignJob {data:*mut c_void,invoke:Invoke,complete:Complete,discard:Discard,pid:u32}
unsafe impl Send for ForeignJob {}
impl Drop for ForeignJob {fn drop(&mut self){if self.pid==std::process::id(){unsafe{(self.discard)(self.data)}}}}
unsafe extern "C" fn submit(context:*const c_void,data:*mut c_void,invoke:Invoke,complete:Complete,discard:Discard) {
    let job=ForeignJob{data,invoke,complete,discard,pid:std::process::id()};
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let host=unsafe{&*context.cast::<Host>()};
        if host.pid!=std::process::id(){std::mem::forget(job);return;}
        let owner=Arc::new(Mutex::new(Some(job)));let initial=owner.clone();
        let call=host.sender.call_async(move |py| {
            let guard=initial.lock().unwrap();let job=guard.as_ref().ok_or_else(||PyRuntimeError::new_err("awaitable observer already settled"))?;
            let pointer=unsafe{(job.invoke)(job.data)};
            if pointer.is_null(){Err(PyErr::fetch(py))}else{Ok(unsafe{Py::from_owned_ptr(py,pointer)})}
        },move |py,result| {
            let job=owner.lock().unwrap().take();
            if let Some(job)=job {
                unsafe{(job.complete)(job.data,result.err().as_ref().map_or(std::ptr::null_mut(),|error|error.value(py).as_ptr()))};
                // Complete consumed the provider-local job; never discard twice.
                std::mem::forget(job);
            }
        });
        // Plain DispatchedResult drop does NOT request cancellation. Its accepted
        // callback/completion retain the original Task and observation closures.
        drop(call);
    }));
}
pub fn export(py:Python<'_>,sender:DispatchSender)->PyResult<Py<PyAny>> {
    let host=Box::new(Host{sender,pid:std::process::id()});
    let context=(&*host as *const Host).cast();
    Ok(PyCapsule::new(py,Export{abi:Abi{version:1,size:std::mem::size_of::<Abi>() as u32,pid:std::process::id(),context,submit:Some(submit)},host:Some(host)},Some(NAME.to_owned()))?.into_any().unbind())
}
pub struct Observer {api:Abi,_capsule:Py<PyAny>}
unsafe impl Send for Observer {} unsafe impl Sync for Observer {}
impl Observer {
    pub fn import(value:&Bound<'_,PyAny>)->PyResult<Arc<Self>> {
        let capsule=value.downcast::<PyCapsule>()?;
        if capsule.name()?.as_deref()!=Some(NAME)||capsule.pointer().is_null()||(capsule.pointer() as usize)%std::mem::align_of::<Abi>()!=0{return Err(PyRuntimeError::new_err("invalid awaitable observer capsule"));}
        #[repr(C)] struct Prefix{version:u32,size:u32}
        let prefix=unsafe{&*capsule.pointer().cast::<Prefix>()};
        if prefix.version!=1||prefix.size!=std::mem::size_of::<Abi>() as u32{return Err(PyRuntimeError::new_err("unsupported awaitable observer ABI"));}
        let api=unsafe{*capsule.pointer().cast::<Abi>()};
        if api.pid!=std::process::id()||api.context.is_null()||api.submit.is_none(){return Err(PyRuntimeError::new_err("awaitable observer inherited across fork or invalid owner"));}
        Ok(Arc::new(Self{api,_capsule:value.clone().unbind()}))
    }
    pub fn observe(self:&Arc<Self>,task:Arc<Py<PyAny>>)->Result<Promise<PyResult<()>>,String> {
        if self.api.pid!=std::process::id(){return Err("awaitable observer inherited across fork".into());}
        let (ready,result)=promise();
        let job=Box::new(Job{task,ready:Some(ready),_observer:self.clone()});
        unsafe{(self.api.submit.unwrap())(self.api.context,Box::into_raw(job).cast(),invoke,complete,discard)};
        Ok(result)
    }
}
struct Job {task:Arc<Py<PyAny>>,ready:Option<Resolver<PyResult<()>>>,_observer:Arc<Observer>}
unsafe extern "C" fn invoke(data:*mut c_void)->*mut pyo3::ffi::PyObject {
    let py=unsafe{Python::assume_gil_acquired()};
    let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||unsafe{&*data.cast::<Job>()}.task.clone_ref(py)));
    match outcome {Ok(value)=>value.into_ptr(),Err(_)=>{PyRuntimeError::new_err("awaitable observer invocation panicked").restore(py);std::ptr::null_mut()}}
}
unsafe extern "C" fn complete(data:*mut c_void,error:*mut pyo3::ffi::PyObject) {
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut job=unsafe{Box::from_raw(data.cast::<Job>())};let py=unsafe{Python::assume_gil_acquired()};
        let value=if error.is_null(){Ok(())}else{Err(PyErr::from_value(unsafe{Bound::from_borrowed_ptr(py,error)}))};
        if let Some(ready)=job.ready.take(){ready.resolve(value);}
    }));
}
unsafe extern "C" fn discard(data:*mut c_void) {
    let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // Dropping the resolver yields None: observation is UNKNOWN, never a
        // successful terminal Task receipt. No Task.cancel is forwarded.
        drop(unsafe{Box::from_raw(data.cast::<Job>())});
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[repr(transparent)]struct Invalid(Abi);unsafe impl Send for Invalid{}
    #[test]
    fn observer_rejects_null_callback_without_dereferencing_foreign_context() {
        pyo3::prepare_freethreaded_python();Python::with_gil(|py| {
            let value=PyCapsule::new(py,Invalid(Abi{version:1,size:std::mem::size_of::<Abi>() as u32,pid:std::process::id(),context:std::ptr::dangling::<u8>().cast(),submit:None}),Some(NAME.to_owned())).unwrap();
            assert!(Observer::import(value.as_any()).is_err());
        });
    }
}
