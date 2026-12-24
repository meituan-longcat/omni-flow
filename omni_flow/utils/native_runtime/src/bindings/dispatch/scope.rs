//! Weak context metadata for the original ActiveCall, never an activity owner.
//! A captured Context can be reused serially. Concurrent calls need independent
//! captures, as the Python adapter documents; sharing one would make ancestry
//! ambiguous because all its Tasks read the same ContextVar value.
use super::{ActiveCall, ActiveCalls};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::{PyCapsule, PyCapsuleMethods, PyTuple, PyDict}};
use std::{ffi::c_void, sync::{Arc, Mutex, Weak}};
const NAME:&std::ffi::CStr=c"omni.native_dispatch.activity.v1";
#[repr(C)]
#[derive(Clone,Copy)]
struct Abi {version:u32,size:u32,pid:u32,data:*const c_void,
    live:unsafe extern "C" fn(*const c_void,*const c_void)->u8}
struct Identity {active:Weak<ActiveCalls>,id:u64}
#[repr(C)]
struct Export {abi:Abi,identity:Option<Box<Identity>>}
unsafe impl Send for Export {}
impl Drop for Export {
    fn drop(&mut self) {if self.abi.pid!=std::process::id() {std::mem::forget(self.identity.take());}}
}
unsafe extern "C" fn live(data:*const c_void,owner:*const c_void)->u8 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let identity=unsafe {&*data.cast::<Identity>()};
        let Some(active)=identity.active.upgrade() else{return 0;};
        if !owner.is_null() && Arc::as_ptr(&active).cast::<c_void>()!=owner {return 0;}
        let live=active.state.lock().unwrap().calls.contains_key(&identity.id);u8::from(live)
    })).unwrap_or(2)
}
fn capsule_live(value:&Bound<'_,PyAny>,owner:*const c_void)->PyResult<bool> {
    let capsule=value.downcast::<PyCapsule>()?;
    if capsule.name()?.as_deref()!=Some(NAME)||capsule.pointer().is_null() {
        return Err(PyRuntimeError::new_err("invalid native dispatch activity capability"));
    }
    let pointer=capsule.pointer().cast::<Abi>();
    let version=unsafe {std::ptr::addr_of!((*pointer).version).read()};
    let size=unsafe {std::ptr::addr_of!((*pointer).size).read()};
    if version!=1||size!=std::mem::size_of::<Abi>() as u32 {return Err(PyRuntimeError::new_err("unsupported dispatch activity ABI"));}
    let abi=unsafe {pointer.read()};
    if abi.pid!=std::process::id()||abi.data.is_null() {return Err(PyRuntimeError::new_err("invalid dispatch activity owner"));}
    match unsafe {(abi.live)(abi.data,owner)} {
        0=>Ok(false),1=>Ok(true),_=>Err(PyRuntimeError::new_err("native dispatch activity query failed")),
    }
}
fn variable(py:Python<'_>)->PyResult<Bound<'_,PyAny>> {
    py.import("omni_flow.utils.native_runtime.calls")?.getattr("_native_dispatch_activity")
}
struct Restore {context:Py<PyAny>,variable:Py<PyAny>,previous:Py<PyAny>,installed:Py<Scope>}
/// Restoration data is held by the existing ActiveCall until physical callback
/// completion, not by a second Task or lifetime registry. Scope keeps only Weak.
pub(super) struct CallContexts {pid:u32,restores:Mutex<Vec<Restore>>}
impl Default for CallContexts {
    fn default()->Self {Self {pid:std::process::id(),restores:Mutex::new(vec![])}}
}
impl CallContexts {
    pub(super) fn restore(&self,py:Python<'_>)->PyResult<()> {
        if self.pid!=std::process::id() {return Err(PyRuntimeError::new_err("dispatch context inherited across fork"));}
        let restores=std::mem::take(&mut *self.restores.lock().unwrap());let mut failure=None;
        // Python calls and reference destruction are outside the metadata lock.
        for item in restores.into_iter().rev() {
            let result=(||->PyResult<()> {
                let current=item.context.call_method1(py,"run",(item.variable.bind(py).getattr("get")?,))?;
                // Preserve a later explicit business/nested replacement.
                if current.as_ptr()==item.installed.as_ptr() {
                    item.context.call_method1(py,"run",(item.variable.bind(py).getattr("set")?,item.previous))?;
                }
                Ok(())
            })();
            if let Err(error)=result {failure=Some(match failure {None=>error,Some(initial)=>super::dispatch_cleanup_error(py,initial,error,"dispatch context restore")});}
        }
        match failure {Some(error)=>Err(error),None=>Ok(())}
    }
}
impl Drop for CallContexts {
    fn drop(&mut self) {if self.pid!=std::process::id() {std::mem::forget(std::mem::take(self.restores.get_mut().unwrap_or_else(|e|e.into_inner())));}}
}
#[pyclass(frozen)]
pub(super) struct Scope {capsules:Py<PyTuple>,contexts:Weak<CallContexts>,occupied_context:usize}
#[pymethods]
impl Scope {
    #[getter]
    fn _native_dispatch_activity_v1(&self,py:Python<'_>)->Py<PyTuple> {self.capsules.clone_ref(py)}
    #[getter]
    fn _native_dispatch_context_v1(&self)->usize {self.occupied_context}
    fn invoke(slf:Py<Self>,py:Python<'_>,context:Py<PyAny>,callback:Py<PyAny>,args:Py<PyAny>,kwargs:Py<PyAny>)->PyResult<Py<PyAny>> {
        Self::install(&slf,py,&context)?;
        Ok(py.import("omni_flow.utils.native_runtime.calls")?.call_method1("_invoke_on_loop_in_context",(context,callback,args,kwargs))?.unbind())
    }
    fn create_task(slf:Py<Self>,py:Python<'_>,context:Py<PyAny>,coroutine:Py<PyAny>)->PyResult<Py<PyAny>> {
        if let Err(error)=Self::install(&slf,py,&context) {let _=coroutine.call_method0(py,"close");return Err(error);}
        let kwargs=PyDict::new(py);kwargs.set_item("context",context)?;
        let result=py.import("asyncio")?.call_method0("get_running_loop")?.call_method("create_task",(coroutine.bind(py),),Some(&kwargs));
        match result {Ok(task)=>Ok(task.unbind()),Err(error)=>{let _=coroutine.call_method0(py,"close");Err(error)}}
    }
}
impl Scope {
    fn install(slf:&Py<Self>,py:Python<'_>,context:&Py<PyAny>)->PyResult<()> {
        let variable=variable(py)?.unbind();
        let previous=context.call_method1(py,"run",(variable.bind(py).getattr("get")?,))?;
        let incoming=slf.borrow(py).capsules.clone_ref(py);
        let leaf=incoming.bind(py).get_item(incoming.bind(py).len()-1)?;
        // Inherited weak metadata cannot extend a completed owner. Ordinary
        // callback adaptation remains valid after that original call retired.
        if !capsule_live(&leaf,std::ptr::null())? {return Ok(());}
        let mut inherited=vec![];
        if !previous.is_none(py) {
            let occupied=previous.bind(py).getattr("_native_dispatch_context_v1")?.extract::<usize>()?;
            let caps=previous.bind(py).getattr("_native_dispatch_activity_v1")?;
            let caps=caps.downcast::<PyTuple>()?;
            if occupied==context.as_ptr() as usize {
                // A repeated adaptation or an existing Task binding for this
                // same original call does not start a second business owner.
                if caps.get_item(caps.len()-1)?.as_ptr()==leaf.as_ptr() {return Ok(());}
                if capsule_live(&caps.get_item(caps.len()-1)?,std::ptr::null())? {
                    return Err(PyRuntimeError::new_err("concurrent dispatch callbacks require independent captured Context objects"));
                }
            }
            // Only a copied Context inherits ancestry. Another call occupying
            // this exact Context is rejected above, never merged as an ancestor.
            for capsule in caps.iter() {if capsule_live(&capsule,std::ptr::null())? {inherited.push(capsule.unbind());}}
        }
        for capsule in incoming.bind(py).iter() {
            if !inherited.iter().any(|old|old.as_ptr()==capsule.as_ptr()) {inherited.push(capsule.unbind());}
        }
        let contexts=slf.borrow(py).contexts.upgrade().ok_or_else(||PyRuntimeError::new_err("dispatch context owner already completed"))?;
        let installed=Py::new(py,Scope {capsules:PyTuple::new(py,inherited)?.unbind(),contexts:Arc::downgrade(&contexts),occupied_context:context.as_ptr() as usize})?;
        // Register before mutation. An immediate failure still goes through the
        // original completion; restoration checks exact installed identity.
        contexts.restores.lock().unwrap().push(Restore {context:context.clone_ref(py),variable:variable.clone_ref(py),previous,installed:installed.clone_ref(py)});
        context.call_method1(py,"run",(variable.bind(py).getattr("set")?,installed))?;
        Ok(())
    }
}
pub(super) fn for_call(py:Python<'_>,call:&ActiveCall)->PyResult<Py<Scope>> {
    let parent=variable(py)?.call_method0("get")?;
    let mut capsules=if parent.is_none(){vec![]}else{
        parent.getattr("_native_dispatch_activity_v1")?.downcast::<PyTuple>()?.iter().map(Bound::unbind).collect()
    };
    let identity=Box::new(Identity {active:Arc::downgrade(&call.active),id:call.id});
    let data=(&*identity as *const Identity).cast();
    let capsule=PyCapsule::new(py,Export {abi:Abi {version:1,size:std::mem::size_of::<Abi>() as u32,pid:std::process::id(),data,live},identity:Some(identity)},Some(NAME.to_owned()))?;
    capsules.push(capsule.into_any().unbind());
    Py::new(py,Scope {capsules:PyTuple::new(py,capsules)?.unbind(),contexts:Arc::downgrade(&call.contexts),occupied_context:0})
}
pub(super) fn with_scope_result<T>(py:Python<'_>,scope:&Py<Scope>,body:impl FnOnce()->PyResult<T>)->(PyResult<T>,Option<PyErr>) {
    let entered=(||->PyResult<_>{let var=variable(py)?;let token=var.call_method1("set",(scope,))?;Ok((var,token))})();
    let (var,token)=match entered {Ok(value)=>value,Err(error)=>return (Err(error),None)};
    let result=body();let reset=var.call_method1("reset",(token,)).err();
    (result,reset)
}
pub(super) fn with_scope<T>(py:Python<'_>,scope:&Py<Scope>,body:impl FnOnce()->PyResult<T>)->PyResult<T> {
    let (result,reset)=with_scope_result(py,scope,body);
    match (result,reset) {
        (Ok(value),None)=>Ok(value),(Err(initial),Some(cleanup))=>Err(super::dispatch_cleanup_error(py,initial,cleanup,"dispatch scope reset")),
        (Err(error),None)|(Ok(_),Some(error))=>Err(error),
    }
}

pub(super) fn with_call<T>(py:Python<'_>,call:&ActiveCall,body:impl FnOnce()->PyResult<T>)->PyResult<T> {
    let scope=for_call(py,call)?;with_scope(py,&scope,body)
}
pub(super) fn bind_task(py:Python<'_>,scope:&Py<Scope>,task:&Py<PyAny>)->PyResult<()> {
    if !task.bind(py).hasattr("get_context")? {return Ok(());}
    Scope::install(scope,py,&task.call_method0(py,"get_context")?)
}
pub(super) fn ensure_external(py:Python<'_>,active:&Arc<ActiveCalls>)->PyResult<()> {
    if active.pid!=std::process::id() {return Err(PyRuntimeError::new_err("dispatch activity inherited across fork"));}
    let scope=variable(py)?.call_method0("get")?;
    if !scope.is_none() {
        for value in scope.getattr("_native_dispatch_activity_v1")?.downcast::<PyTuple>()?.iter() {
            if capsule_live(&value,Arc::as_ptr(active).cast())? {
                return Err(PyRuntimeError::new_err("cannot close dispatcher from its active callback or child finalizer"));
            }
        }
    }
    let current=py.import("asyncio")?.call_method0("current_task");
    if let Ok(current)=current {if !current.is_none() {
        let targets:Vec<_>=active.state.lock().unwrap().calls.values().filter_map(|entry|entry.target.upgrade()).collect();
        for target in targets {let target=target.lock().unwrap().clone();if target.as_ref().is_some_and(|target|target.as_ptr()==current.as_ptr()) {
            return Err(PyRuntimeError::new_err("cannot close dispatcher from its active callback"));
        }}
    }}
    Ok(())
}
