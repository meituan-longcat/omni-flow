//! Versioned access to an existing pinned business session across cdylibs.
//! Only C callbacks/opaque pointers cross the ABI; each library owns its jobs
//! and result promises. Accepted jobs retain both libraries through completion.
use crate::bindings::business::BusinessSession;
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyCapsule};
use std::{ffi::c_void, sync::Arc};

const NAME: &std::ffi::CStr = c"omni.python_rust_bridge.business_executor.v1";
type Complete = unsafe extern "C" fn(*mut c_void, *mut pyo3::ffi::PyObject);

#[repr(C)]
struct Header {
    version: u32,
    size: u32,
    pid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Abi {
    version: u32,
    size: u32,
    pid: u32,
    context: *const c_void,
    retain: unsafe extern "C" fn(*const c_void),
    release: unsafe extern "C" fn(*const c_void),
    submit: unsafe extern "C" fn(*const c_void, *mut c_void, Complete),
}

#[repr(transparent)]
struct Export(Abi);
// The context owns a BusinessSession; access is confined to its pinned worker.
unsafe impl Send for Export {}
impl Drop for Export {
    fn drop(&mut self) {
        unsafe { (self.0.release)(self.0.context) }
    }
}

unsafe extern "C" fn retain(pointer: *const c_void) {
    unsafe { Arc::increment_strong_count(pointer.cast::<BusinessSession>()) }
}

unsafe extern "C" fn release(pointer: *const c_void) {
    if unsafe { &*pointer.cast::<BusinessSession>() }.pid() != std::process::id() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(unsafe { Arc::from_raw(pointer.cast::<BusinessSession>()) });
    }));
}

struct Job {
    data: *mut c_void,
    complete: Complete,
    done: bool,
}
// The consumer transfers exclusive ownership of data until complete is called.
unsafe impl Send for Job {}
impl Job {
    fn finish(mut self, py: Python<'_>, error: Option<PyErr>) {
        self.done = true;
        unsafe {
            (self.complete)(
                self.data,
                error.as_ref().map_or(std::ptr::null_mut(), |e| e.value(py).as_ptr()),
            )
        };
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        if !self.done {
            crate::bindings::python::with_python(|py| unsafe {
                (self.complete)(
                    self.data,
                    PyRuntimeError::new_err("business executor stopped before callback")
                        .value(py).as_ptr(),
                )
            });
        }
    }
}

unsafe extern "C" fn submit(context: *const c_void, data: *mut c_void, complete: Complete) {
    let job = Job { data, complete, done: false };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let session = unsafe { &*context.cast::<BusinessSession>() };
        if session.pid() != std::process::id() {
            return;
        }
        // A queued native continuation acquires Python only for this callback.
        // Failure drops the owned Job and completes its consumer exactly once.
        let _ = session.call_native(move |py| {
            job.finish(py, None);
            Ok(())
        });
    }));
}

pub fn export(py: Python<'_>, session: BusinessSession) -> PyResult<Py<PyAny>> {
    let context = Arc::into_raw(Arc::new(session)).cast();
    Ok(PyCapsule::new(py, Export(Abi {
        version: 1,
        size: std::mem::size_of::<Abi>() as u32,
        pid: std::process::id(),
        context,
        retain,
        release,
        submit,
    }), Some(NAME.to_owned()))?.into_any().unbind())
}

pub struct Executor {
    api: Abi,
    _capsule: Py<PyAny>,
}
// The retained provider owns all synchronization; no Rust reference crosses it.
unsafe impl Send for Executor {}
unsafe impl Sync for Executor {}
impl Drop for Executor {
    fn drop(&mut self) {
        if self.api.pid == std::process::id() {
            unsafe { (self.api.release)(self.api.context) }
        }
    }
}
impl Executor {
    pub fn import(value: &Bound<'_, PyAny>) -> PyResult<Arc<Self>> {
        let capsule = value.downcast::<PyCapsule>()?;
        if capsule.name()?.as_deref() != Some(NAME) {
            return Err(PyRuntimeError::new_err("unsupported business executor capsule"));
        }
        // Inspect the common header before reading the complete function table.
        let header = unsafe { &*capsule.pointer().cast::<Header>() };
        if header.version != 1 || header.size < std::mem::size_of::<Abi>() as u32
            || header.pid != std::process::id()
        {
            return Err(PyRuntimeError::new_err("unsupported business executor ABI or fork"));
        }
        let api = unsafe { *capsule.pointer().cast::<Abi>() };
        if api.context.is_null() {
            return Err(PyRuntimeError::new_err("null business executor context"));
        }
        unsafe { (api.retain)(api.context) };
        Ok(Arc::new(Self { api, _capsule: value.clone().unbind() }))
    }

    pub fn call<T, F>(self: &Arc<Self>, body: F) -> crate::promise::Promise<PyResult<T>>
    where
        T: Send + 'static,
        F: for<'py> FnOnce(Python<'py>) -> PyResult<T> + Send + 'static,
    {
        let (resolve, result) = crate::promise::promise();
        if self.api.pid != std::process::id() {
            resolve.resolve(Err(PyRuntimeError::new_err("business executor inherited across fork")));
            return result;
        }
        let job = Box::new(Consumer { body, resolve, _owner: self.clone() });
        unsafe { (self.api.submit)(self.api.context, Box::into_raw(job).cast(), complete::<T, F>) };
        result
    }
}

struct Consumer<T: Send + 'static, F> {
    body: F,
    resolve: crate::promise::Resolver<PyResult<T>>,
    _owner: Arc<Executor>,
}

unsafe extern "C" fn complete<T, F>(data: *mut c_void, error: *mut pyo3::ffi::PyObject)
where
    T: Send + 'static,
    F: for<'py> FnOnce(Python<'py>) -> PyResult<T> + Send + 'static,
{
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let job = unsafe { Box::from_raw(data.cast::<Consumer<T, F>>()) };
        let py = unsafe { Python::assume_gil_acquired() };
        let value = if error.is_null() {
            (job.body)(py)
        } else {
            Err(PyErr::from_value(unsafe { Bound::from_borrowed_ptr(py, error) }))
        };
        job.resolve.resolve(value);
    }));
}
