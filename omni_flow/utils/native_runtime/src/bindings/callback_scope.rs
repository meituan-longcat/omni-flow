//! Weak context metadata for an original owner's currently executing close
//! callback. Liveness is queried from that owner/stage; this owns no work.
use pyo3::{exceptions::PyRuntimeError,prelude::*,types::{PyCapsule,PyCapsuleMethods,PyTuple}};
use std::{ffi::c_void,sync::{Arc,Weak}};
const NAME:&std::ffi::CStr=c"omni.native_close_callback.v1";
#[repr(C)]
#[derive(Clone,Copy)]
struct Abi {version:u32,size:u32,pid:u32,data:*const c_void,live:unsafe extern "C" fn(*const c_void,*const c_void)->u8}
struct Identity<O,S> {owner:Weak<O>,stage:Weak<S>,active:fn(&O,&S)->bool}
#[repr(C)]
struct Export<O,S> {abi:Abi,identity:Option<Box<Identity<O,S>>>}
unsafe impl<O:Send+Sync,S:Send+Sync> Send for Export<O,S> {}
impl<O,S> Drop for Export<O,S> {fn drop(&mut self) {if self.abi.pid!=std::process::id(){std::mem::forget(self.identity.take());}}}
unsafe extern "C" fn live<O:Send+Sync,S:Send+Sync>(data:*const c_void,target:*const c_void)->u8 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let value=unsafe{&*data.cast::<Identity<O,S>>()};
        let (Some(owner),Some(stage))=(value.owner.upgrade(),value.stage.upgrade()) else{return 0;};
        if Arc::as_ptr(&owner).cast::<c_void>()!=target{return 0;}
        u8::from((value.active)(&owner,&stage))
    })).unwrap_or(2)
}
fn variable(py:Python<'_>)->PyResult<Bound<'_,PyAny>> {py.import("omni_flow.utils.native_runtime.calls")?.getattr("_native_close_callback")}
/// The callback must set/reset its ORIGINAL stage's active fact around this
/// scope. Inherited child contexts contain only weak, versioned capabilities.
pub fn with_close_callback<O:Send+Sync+'static,S:Send+Sync+'static,T>(py:Python<'_>,owner:&Arc<O>,stage:&Arc<S>,active:fn(&O,&S)->bool,body:impl FnOnce()->PyResult<T>)->PyResult<T> {
    let var=variable(py)?;
    let previous=var.call_method0("get")?;
    let mut values=previous.downcast::<PyTuple>()?.iter().map(Bound::unbind).collect::<Vec<_>>();
    let identity=Box::new(Identity {owner:Arc::downgrade(owner),stage:Arc::downgrade(stage),active});
    let data=(&*identity as *const Identity<O,S>).cast();
    let capsule=PyCapsule::new(py,Export {abi:Abi{version:1,size:std::mem::size_of::<Abi>() as u32,pid:std::process::id(),data,live:live::<O,S>},identity:Some(identity)},Some(NAME.to_owned()))?;
    values.push(capsule.into_any().unbind());
    let token=var.call_method1("set",(PyTuple::new(py,values)?,))?;
    let result=body();let restored=var.call_method1("reset",(token,));
    match (result,restored) {
        (Ok(value),Ok(_))=>Ok(value),(Err(error),Ok(_))=>Err(error),
        (Ok(_),Err(error))=>Err(error),
        (Err(original),Err(restore))=>Err(super::errors::cleanup_failure(py,original,restore,"close callback context restoration")),
    }
}
// A weak owner identity can be handed to a participant in another cdylib.
// Only its versioned liveness callback crosses that boundary, never Weak<O>.
const OWNER_NAME:&std::ffi::CStr=c"omni.native_close_owner.v1";
#[repr(C)] #[derive(Clone,Copy)]
struct OwnerAbi {callback:Abi,identity:*const c_void}
pub fn export_owner<O:Send+Sync+'static>(py:Python<'_>,owner:&Arc<O>)->PyResult<Py<PyAny>> {
    struct Owner<O>(Weak<O>);
    unsafe extern "C" fn owner_live<O:Send+Sync>(data:*const c_void,target:*const c_void)->u8 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let owner=unsafe{&*data.cast::<Owner<O>>()};
            u8::from(owner.0.upgrade().is_some_and(|value|Arc::as_ptr(&value).cast::<c_void>()==target))
        })).unwrap_or(2)
    }
    #[repr(C)] struct OwnerExport<O>{abi:OwnerAbi,owner:Option<Box<Owner<O>>>}
    unsafe impl<O:Send+Sync> Send for OwnerExport<O>{}
    impl<O> Drop for OwnerExport<O>{fn drop(&mut self){if self.abi.callback.pid!=std::process::id(){std::mem::forget(self.owner.take());}}}
    let identity=Box::new(Owner(Arc::downgrade(owner)));let data=(&*identity as *const Owner<O>).cast();
    Ok(PyCapsule::new(py,OwnerExport{abi:OwnerAbi{callback:Abi{version:1,size:std::mem::size_of::<OwnerAbi>() as u32,pid:std::process::id(),data,live:owner_live::<O>},identity:Arc::as_ptr(owner).cast()},owner:Some(identity)},Some(OWNER_NAME.to_owned()))?.into_any().unbind())
}
pub struct ImportedOwner {abi:Abi,identity:*const c_void,_capsule:Py<PyAny>}
unsafe impl Send for ImportedOwner{} unsafe impl Sync for ImportedOwner{}
impl ImportedOwner {
    pub fn same_owner(&self,other:&Self)->bool{self.identity==other.identity && self.abi.pid==other.abi.pid}
    pub fn import(value:&Bound<'_,PyAny>)->PyResult<Arc<Self>> {
        let capsule=value.downcast::<PyCapsule>()?;
        if capsule.name()?.as_deref()!=Some(OWNER_NAME)||capsule.pointer().is_null()||(capsule.pointer() as usize)%std::mem::align_of::<Abi>()!=0{return Err(PyRuntimeError::new_err("invalid native close owner capsule"));}
        #[repr(C)] struct Prefix{version:u32,size:u32}
        let prefix=unsafe{&*capsule.pointer().cast::<Prefix>()};
        if prefix.version!=1||prefix.size!=std::mem::size_of::<OwnerAbi>() as u32{return Err(PyRuntimeError::new_err("unsupported native close owner ABI"));}
        let owner=unsafe{*capsule.pointer().cast::<OwnerAbi>()};let abi=owner.callback;
        if abi.pid!=std::process::id()||abi.data.is_null(){return Err(PyRuntimeError::new_err("native close owner inherited across fork or invalid owner"));}
        Ok(Arc::new(Self{abi,identity:owner.identity,_capsule:value.clone().unbind()}))
    }
}
pub fn with_imported_close_callback<S:Send+Sync+'static,T>(py:Python<'_>,owner:&Arc<ImportedOwner>,stage:&Arc<S>,active:fn(&S)->bool,body:impl FnOnce()->PyResult<T>)->PyResult<T> {
    struct Remote<S>{owner:Arc<ImportedOwner>,stage:Weak<S>,active:fn(&S)->bool}
    unsafe extern "C" fn remote_live<S:Send+Sync>(data:*const c_void,target:*const c_void)->u8 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let value=unsafe{&*data.cast::<Remote<S>>()};
            if value.owner.abi.pid!=std::process::id(){return 2;}
            let Some(stage)=value.stage.upgrade() else{return 0;};
            if !(value.active)(&stage){return 0;}
            unsafe{(value.owner.abi.live)(value.owner.abi.data,target)}
        })).unwrap_or(2)
    }
    #[repr(C)] struct RemoteExport<S>{abi:Abi,identity:Option<Box<Remote<S>>>}
    unsafe impl<S:Send+Sync> Send for RemoteExport<S>{}
    impl<S> Drop for RemoteExport<S>{fn drop(&mut self){if self.abi.pid!=std::process::id(){std::mem::forget(self.identity.take());}}}
    let var=variable(py)?;let previous=var.call_method0("get")?;
    let mut values=previous.downcast::<PyTuple>()?.iter().map(Bound::unbind).collect::<Vec<_>>();
    let identity=Box::new(Remote{owner:owner.clone(),stage:Arc::downgrade(stage),active});
    let data=(&*identity as *const Remote<S>).cast();
    let capsule=PyCapsule::new(py,RemoteExport{abi:Abi{version:1,size:std::mem::size_of::<Abi>() as u32,pid:std::process::id(),data,live:remote_live::<S>},identity:Some(identity)},Some(NAME.to_owned()))?;
    values.push(capsule.into_any().unbind());
    let token=var.call_method1("set",(PyTuple::new(py,values)?,))?;
    let result=body();let restored=var.call_method1("reset",(token,));
    match (result,restored){(Ok(value),Ok(_))=>Ok(value),(Err(error),Ok(_))=>Err(error),(Ok(_),Err(error))=>Err(error),
        (Err(original),Err(restore))=>Err(super::errors::cleanup_failure(py,original,restore,"close callback context restoration"))}
}
pub fn ensure_external<O>(py:Python<'_>,owner:&Arc<O>)->PyResult<()> {
    for value in variable(py)?.call_method0("get")?.downcast::<PyTuple>()?.iter() {
        let capsule=value.downcast::<PyCapsule>()?;
        if capsule.name()?.as_deref()!=Some(NAME)||capsule.pointer().is_null(){return Err(PyRuntimeError::new_err("invalid native close callback capability"));}
        let pointer=capsule.pointer().cast::<Abi>();
        let version=unsafe{std::ptr::addr_of!((*pointer).version).read()};
        let size=unsafe{std::ptr::addr_of!((*pointer).size).read()};
        if version!=1||size!=std::mem::size_of::<Abi>() as u32{return Err(PyRuntimeError::new_err("unsupported native close callback ABI"));}
        let abi=unsafe{pointer.read()};
        if abi.pid!=std::process::id()||abi.data.is_null(){return Err(PyRuntimeError::new_err("native close callback inherited across fork or invalid owner"));}
        match unsafe{(abi.live)(abi.data,Arc::as_ptr(owner).cast())} {
            0=>{},1=>return Err(PyRuntimeError::new_err("cannot close owner from its active callback or child")),
            _=>return Err(PyRuntimeError::new_err("native close callback liveness query failed")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool,Ordering};
    static TEST:std::sync::Mutex<()>=std::sync::Mutex::new(());
    #[test]
    fn original_owner_only_and_context_restoration_and_expired_child() {
        let _serial=TEST.lock().unwrap();pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let owner=Arc::new(());let other=Arc::new(());let stage=Arc::new(AtomicBool::new(true));
            let var=variable(py).unwrap();let prior=var.call_method0("get").unwrap();
            let captured=with_close_callback(py,&owner,&stage,|_,stage|stage.load(Ordering::Acquire),|| {
                assert!(ensure_external(py,&owner).unwrap_err().to_string().contains("active callback"));
                ensure_external(py,&other).unwrap();Ok(var.call_method0("get")?.unbind())
            }).unwrap();
            assert!(var.call_method0("get").unwrap().is(&prior));
            drop(stage);
            let token=var.call_method1("set",(captured,)).unwrap();
            // An inherited context owns no stage and cannot revive it.
            ensure_external(py,&owner).unwrap();var.call_method1("reset",(token,)).unwrap();
        });
    }
    #[test]
    fn imported_owner_keeps_identity_and_only_current_invocation_is_live() {
        let _serial=TEST.lock().unwrap();pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let owner=Arc::new(());let other=Arc::new(());
            let capability=export_owner(py,&owner).unwrap();
            let imported=ImportedOwner::import(capability.bind(py)).unwrap();
            let again=ImportedOwner::import(export_owner(py,&owner).unwrap().bind(py)).unwrap();
            assert!(imported.same_owner(&again));
            let stage=Arc::new(AtomicBool::new(true));let var=variable(py).unwrap();
            let inherited=with_imported_close_callback(py,&imported,&stage,|stage|stage.load(Ordering::Acquire),|| {
                assert!(ensure_external(py,&owner).unwrap_err().to_string().contains("active callback"));
                ensure_external(py,&other)?;Ok(var.call_method0("get")?.unbind())
            }).unwrap();
            drop(stage);let next_stage=Arc::new(AtomicBool::new(true));
            let token=var.call_method1("set",(inherited,)).unwrap();
            ensure_external(py,&owner).unwrap();
            with_imported_close_callback(py,&imported,&next_stage,|stage|stage.load(Ordering::Acquire),||{
                assert!(ensure_external(py,&owner).is_err());Ok(())
            }).unwrap();
            ensure_external(py,&owner).unwrap();var.call_method1("reset",(token,)).unwrap();
        });
    }
    #[test]
    fn body_and_restore_failures_keep_both_actual_exception_graphs() {
        let _serial=TEST.lock().unwrap();pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let calls=py.import("omni_flow.utils.native_runtime.calls").unwrap();
            let original_variable=calls.getattr("_native_close_callback").unwrap();
            let fixture=PyModule::from_code(py,c"class BrokenRestore:\n def __init__(self,var):\n  self.var=var\n  self.failure=OSError('actual restoration failure')\n  self.failure.__cause__=LookupError('restoration cause')\n def get(self): return self.var.get()\n def set(self,value): return self.var.set(value)\n def reset(self,token):\n  self.var.reset(token)\n  raise self.failure\noriginal=ValueError('actual business failure')\noriginal.__cause__=KeyError('business cause')\n",c"scope_failure.py",c"scope_failure").unwrap();
            let wrapper=fixture.getattr("BrokenRestore").unwrap().call1((&original_variable,)).unwrap();
            let original=fixture.getattr("original").unwrap();let restoration=wrapper.getattr("failure").unwrap();
            calls.setattr("_native_close_callback",&wrapper).unwrap();
            let result:PyResult<()>=with_close_callback(py,&Arc::new(()),&Arc::new(()),|_,_|true,||Err(PyErr::from_value(original.clone())));
            calls.setattr("_native_close_callback",&original_variable).unwrap();
            let error=result.unwrap_err();let cause=error.cause(py).unwrap();
            let children=cause.value(py).getattr("exceptions").unwrap();
            assert!(children.get_item(0).unwrap().is(&original));assert!(children.get_item(1).unwrap().is(&restoration));
            assert!(original.getattr("__cause__").unwrap().is_instance_of::<pyo3::exceptions::PyKeyError>());
            assert!(restoration.getattr("__cause__").unwrap().is_instance_of::<pyo3::exceptions::PyLookupError>());
            assert_eq!(original_variable.call_method0("get").unwrap().downcast::<PyTuple>().unwrap().len(),0);
        });
    }
}
