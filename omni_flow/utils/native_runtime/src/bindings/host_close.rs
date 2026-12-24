//! One native shutdown coordinator per interpreter, shared through a C ABI.
//! This boundary is deliberately caller-thread, unlike asynchronous services:
//! closing a future/business worker from its own queue would self-deadlock.
use crate::host_group::{CloseError, Failure, HostGroup};
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyCapsule, PyCapsuleMethods, PyDict, PyList},
};
use std::{
    ffi::{c_void, CStr},
    sync::Arc,
};

const CAPSULE: &CStr = c"omni.python_rust_bridge.host_group.v1";
const KEY: &str = "omni.native_host_group.v1";
const VERSION: u32 = 1;
// Stage 0 validates every original caller domain before any blocking call.
// 1 drains native work and settles host construction, 2 seals all async owner
// admission (rollback on failure), 3 joins loops, 4 joins business workers,
// 5 stops native/completion workers. No phase comes from model identity.
const BARRIER: u32 = 1;
type Retain = unsafe extern "C" fn(*const c_void);
type Invoke = unsafe extern "C" fn(*const c_void) -> i32;

/// The caller owns this interpreter's GIL. The provider releases it around
/// native waits/joins; failure leaves the actual exception on this thread.
/// Borrowed tables are copied during registration and their owner retained.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostCloseV1 {
    version: u32,
    size: u32,
    pid: u32,
    flags: u32,
    interpreter: i64,
    identity: usize,
    context: *const c_void,
    retain: Option<Retain>,
    release: Option<Retain>,
    invoke: Option<Invoke>,
    rollback: Option<Invoke>,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct GroupV1 {
    version: u32,
    size: u32,
    pid: u32,
    flags: u32,
    interpreter: i64,
    context: *const c_void,
    retain: Option<Retain>,
    release: Option<Retain>,
    register: Option<unsafe extern "C" fn(*const c_void, u32, *const HostCloseV1) -> i32>,
    close: Option<Invoke>,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Prefix {
    version: u32,
    size: u32,
}

fn interpreter(py: Python<'_>) -> PyResult<i64> {
    let current = unsafe { pyo3::ffi::PyInterpreterState_Get() };
    // The existing process-local business/task hosts attach with with_gil.
    // A per-interpreter capsule cannot make these hosts subinterpreter-safe.
    if current != unsafe { pyo3::ffi::PyInterpreterState_Main() } {
        return Err(PyRuntimeError::new_err(
            "native runtime hosts do not support subinterpreters",
        ));
    }
    let identity = unsafe { pyo3::ffi::PyInterpreterState_GetID(current) };
    if identity < 0 {
        Err(PyErr::fetch(py))
    } else {
        Ok(identity)
    }
}
fn check(py: Python<'_>, pid: u32, expected: i64) -> PyResult<()> {
    if pid != std::process::id() {
        return Err(PyRuntimeError::new_err(
            "native host group inherited across fork",
        ));
    }
    if interpreter(py)? != expected {
        return Err(PyRuntimeError::new_err(
            "native host belongs to another interpreter",
        ));
    }
    Ok(())
}
fn restore(operation: impl FnOnce(Python<'_>) -> PyResult<()>) -> i32 {
    // This is an attached-interpreter ABI, never a native worker callback.
    if unsafe { pyo3::ffi::PyGILState_Check() } == 0 {
        return -1;
    }
    let py = unsafe { Python::assume_gil_acquired() };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| operation(py)))
        .unwrap_or_else(|_| Err(PyRuntimeError::new_err("native host shutdown panicked")));
    match outcome {
        Ok(()) => 0,
        Err(error) => {
            error.restore(py);
            -1
        }
    }
}
fn received(py: Python<'_>, status: i32) -> PyResult<()> {
    if unsafe { pyo3::ffi::PyErr_Occurred() }.is_null() {
        if status == 0 {
            Ok(())
        } else {
            Err(PyRuntimeError::new_err(
                "native host close returned no failure receipt",
            ))
        }
    } else {
        Err(PyErr::fetch(py))
    }
}

struct OriginalHost {
    pid: u32,
    interpreter: i64,
    close: for<'py> fn(Python<'py>) -> PyResult<()>,
    rollback: Option<for<'py> fn(Python<'py>) -> PyResult<()>>,
    _library: Py<PyAny>,
}
unsafe extern "C" fn retain_host(context: *const c_void) {
    unsafe {
        Arc::increment_strong_count(context.cast::<OriginalHost>());
    }
}
unsafe extern "C" fn release_host(context: *const c_void) {
    if unsafe { &*context.cast::<OriginalHost>() }.pid != std::process::id() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(unsafe { Arc::from_raw(context.cast::<OriginalHost>()) })
    }));
}
unsafe extern "C" fn close_host(context: *const c_void) -> i32 {
    restore(|py| {
        let owner = unsafe { &*context.cast::<OriginalHost>() };
        check(py, owner.pid, owner.interpreter)?;
        (owner.close)(py)
    })
}
unsafe extern "C" fn rollback_host(context: *const c_void) -> i32 {
    restore(|py| {
        let owner = unsafe { &*context.cast::<OriginalHost>() };
        check(py, owner.pid, owner.interpreter)?;
        owner
            .rollback
            .ok_or_else(|| PyRuntimeError::new_err("native host rollback is absent"))?(py)
    })
}

struct ImportedHost(HostCloseV1);
unsafe impl Send for ImportedHost {}
unsafe impl Sync for ImportedHost {}
impl ImportedHost {
    fn call(&self) -> PyResult<()> {
        let py = unsafe { Python::assume_gil_acquired() };
        check(py, self.0.pid, self.0.interpreter)?;
        received(py, unsafe { (self.0.invoke.unwrap())(self.0.context) })
    }
    fn rollback(&self) -> PyResult<()> {
        let py = unsafe { Python::assume_gil_acquired() };
        check(py, self.0.pid, self.0.interpreter)?;
        received(py, unsafe { (self.0.rollback.unwrap())(self.0.context) })
    }
}
impl Drop for ImportedHost {
    fn drop(&mut self) {
        if self.0.pid == std::process::id() {
            unsafe { (self.0.release.unwrap())(self.0.context) }
        }
    }
}
struct Group {
    pid: u32,
    interpreter: i64,
    hooks: HostGroup<PyErr>,
    _library: Py<PyAny>,
}
unsafe extern "C" fn retain_group(context: *const c_void) {
    unsafe {
        Arc::increment_strong_count(context.cast::<Group>());
    }
}
unsafe extern "C" fn release_group(context: *const c_void) {
    if unsafe { &*context.cast::<Group>() }.pid != std::process::id() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(unsafe { Arc::from_raw(context.cast::<Group>()) })
    }));
}
unsafe extern "C" fn register_host(
    context: *const c_void,
    phase: u32,
    provider: *const HostCloseV1,
) -> i32 {
    restore(|py| {
        let group = unsafe { &*context.cast::<Group>() };
        check(py, group.pid, group.interpreter)?;
        if provider.is_null() || (provider as usize) % std::mem::align_of::<HostCloseV1>() != 0 {
            return Err(PyRuntimeError::new_err("invalid native host close pointer"));
        }
        let prefix = unsafe { std::ptr::read(provider.cast::<Prefix>()) };
        if prefix.version != VERSION || prefix.size != std::mem::size_of::<HostCloseV1>() as u32 {
            return Err(PyRuntimeError::new_err("unsupported native host close ABI"));
        }
        let host = unsafe { std::ptr::read(provider) };
        check(py, host.pid, host.interpreter)?;
        if phase > crate::host_group::LAST_PHASE as u32
            || host.rollback.is_some()
                && (phase != crate::host_group::SEAL_PHASE as u32 || host.flags & BARRIER == 0)
            || host.flags & !BARRIER != 0
            || host.identity == 0
            || host.context.is_null()
            || host.retain.is_none()
            || host.release.is_none()
            || host.invoke.is_none()
        {
            return Err(PyRuntimeError::new_err(
                "invalid native host close owner or callbacks",
            ));
        }
        unsafe { (host.retain.unwrap())(host.context) };
        let imported = Arc::new(ImportedHost(host));
        let rollback = host.rollback.map(|_| {
            let imported = imported.clone();
            Arc::new(move || imported.rollback()) as crate::host_group::Close<PyErr>
        });
        group
            .hooks
            .register_with_rollback(
                host.identity,
                phase as u8,
                host.flags & BARRIER != 0,
                Arc::new(move || imported.call()),
                rollback,
            )
            .map_err(PyRuntimeError::new_err)
    })
}
fn close_error(py: Python<'_>, error: CloseError<PyErr>) -> PyErr {
    match error {
        CloseError::Unavailable(message) => PyRuntimeError::new_err(message),
        CloseError::Failed(failures) => {
            let errors = failures
                .into_iter()
                .map(|failure| match failure {
                    Failure::Hook(error) => error,
                    Failure::Panicked => {
                        PyRuntimeError::new_err("native host shutdown hook panicked")
                    }
                })
                .collect::<Vec<_>>();
            let aggregate = PyRuntimeError::new_err(format!(
                "native host shutdown failed ({} error(s))",
                errors.len()
            ));
            // Preserve all actual provider exceptions, including identity and
            // physical uncertainty. No Python callback/error registry is used.
            let cause = (|| -> PyResult<PyErr> {
                let values = PyList::new(py, errors.iter().map(|error| error.value(py)))?;
                Ok(PyErr::from_value(
                    py.import("builtins")?
                        .getattr("BaseExceptionGroup")?
                        .call1(("native host shutdown failures", values))?,
                ))
            })();
            aggregate.set_cause(py, Some(cause.unwrap_or_else(|error| error)));
            aggregate
        }
    }
}
unsafe extern "C" fn close_group(context: *const c_void) -> i32 {
    restore(|py| {
        let group = unsafe { &*context.cast::<Group>() };
        check(py, group.pid, group.interpreter)?;
        group.hooks.close().map_err(|error| close_error(py, error))
    })
}
#[repr(C)]
struct ExportedGroup(GroupV1);
unsafe impl Send for ExportedGroup {}
impl Drop for ExportedGroup {
    fn drop(&mut self) {
        unsafe { (self.0.release.unwrap())(self.0.context) }
    }
}
fn table(capsule: &Bound<'_, PyCapsule>) -> PyResult<GroupV1> {
    if capsule.name()? != Some(CAPSULE)
        || capsule.pointer().is_null()
        || (capsule.pointer() as usize) % std::mem::align_of::<GroupV1>() != 0
    {
        return Err(PyRuntimeError::new_err(
            "expected versioned native host group capsule",
        ));
    }
    let prefix = unsafe { std::ptr::read(capsule.pointer().cast::<Prefix>()) };
    if prefix.version != VERSION || prefix.size != std::mem::size_of::<GroupV1>() as u32 {
        return Err(PyRuntimeError::new_err("unsupported native host group ABI"));
    }
    let api = unsafe { std::ptr::read(capsule.pointer().cast::<GroupV1>()) };
    check(capsule.py(), api.pid, api.interpreter)?;
    if api.flags != 0
        || api.context.is_null()
        || api.retain.is_none()
        || api.release.is_none()
        || api.register.is_none()
        || api.close.is_none()
    {
        return Err(PyRuntimeError::new_err(
            "invalid native host group owner or callbacks",
        ));
    }
    Ok(api)
}
#[pyclass]
struct NativeHostShutdown {
    group: Py<PyCapsule>,
}
#[pymethods]
impl NativeHostShutdown {
    fn __call__(&self, py: Python<'_>) -> PyResult<()> {
        let api = table(self.group.bind(py))?;
        received(py, unsafe { (api.close.unwrap())(api.context) })
    }
}
fn dictionary(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    interpreter(py)?;
    let pointer =
        unsafe { pyo3::ffi::PyInterpreterState_GetDict(pyo3::ffi::PyInterpreterState_Get()) };
    if pointer.is_null() {
        return Err(PyRuntimeError::new_err(
            "native host interpreter dictionary unavailable",
        ));
    }
    Ok(unsafe { Bound::from_borrowed_ptr(py, pointer) }.downcast_into::<PyDict>()?)
}
fn group<'py>(module: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyCapsule>> {
    let py = module.py();
    let dict = dictionary(py)?;
    if let Some(existing) = dict.get_item(KEY)? {
        let capsule = existing.downcast_into::<PyCapsule>()?;
        table(&capsule)?;
        return Ok(capsule);
    }
    let owner = Arc::new(Group {
        pid: std::process::id(),
        interpreter: interpreter(py)?,
        hooks: HostGroup::new(),
        _library: module.clone().into_any().unbind(),
    });
    let exported = ExportedGroup(GroupV1 {
        version: VERSION,
        size: std::mem::size_of::<GroupV1>() as u32,
        pid: owner.pid,
        flags: 0,
        interpreter: owner.interpreter,
        context: Arc::into_raw(owner).cast(),
        retain: Some(retain_group),
        release: Some(release_group),
        register: Some(register_host),
        close: Some(close_group),
    });
    let capsule = PyCapsule::new(py, exported, Some(CAPSULE.to_owned()))?;
    let shutdown = Py::new(
        py,
        NativeHostShutdown {
            group: capsule.clone().unbind(),
        },
    )?;
    dict.set_item(KEY, &capsule)?;
    let registered = py
        .import("atexit")
        .and_then(|atexit| atexit.call_method1("register", (shutdown,)));
    if let Err(error) = registered {
        // A failed first import must not leave an unregistered group which a
        // later extension mistakes for a successfully installed exit hook.
        let _ = dict.del_item(KEY);
        return Err(error);
    }
    Ok(capsule)
}
pub fn register(
    module: &Bound<'_, PyModule>,
    phase: u8,
    barrier: bool,
    close: for<'py> fn(Python<'py>) -> PyResult<()>,
) -> PyResult<()> {
    register_with_rollback(module, phase, barrier, close, None)
}
pub fn register_with_rollback(
    module: &Bound<'_, PyModule>,
    phase: u8,
    barrier: bool,
    close: for<'py> fn(Python<'py>) -> PyResult<()>,
    rollback: Option<for<'py> fn(Python<'py>) -> PyResult<()>>,
) -> PyResult<()> {
    let py = module.py();
    let capsule = group(module)?;
    let api = table(&capsule)?;
    let owner = Arc::new(OriginalHost {
        pid: std::process::id(),
        interpreter: interpreter(py)?,
        close,
        rollback,
        _library: module.clone().into_any().unbind(),
    });
    let context = Arc::into_raw(owner).cast();
    let provider = HostCloseV1 {
        version: VERSION,
        size: std::mem::size_of::<HostCloseV1>() as u32,
        pid: std::process::id(),
        flags: if barrier { BARRIER } else { 0 },
        interpreter: interpreter(py)?,
        identity: close as usize,
        context,
        retain: Some(retain_host),
        release: Some(release_host),
        invoke: Some(close_host),
        rollback: rollback.map(|_| rollback_host as Invoke),
    };
    let outcome = received(py, unsafe {
        (api.register.unwrap())(api.context, phase as u32, &provider)
    });
    unsafe { release_host(context) };
    outcome
}

/// Explicit retry of the same process-exit coordinator. It does not cancel
/// requests: the application's actual physical owners must already be drained.
#[pyfunction]
pub fn close_native_hosts(py: Python<'_>) -> PyResult<()> {
    if let Some(value) = dictionary(py)?.get_item(KEY)? {
        let capsule = value.downcast_into::<PyCapsule>()?;
        let api = table(&capsule)?;
        received(py, unsafe { (api.close.unwrap())(api.context) })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
