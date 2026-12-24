//! Python capsule adaptation for the shared native service ABI.
pub use crate::service_abi::*;
use std::sync::Arc;

#[cfg(feature="python")]
pub fn import_capsule(capsule:&pyo3::Bound<'_,pyo3::types::PyCapsule>) -> pyo3::PyResult<Arc<NativeService>> {
    use pyo3::{types::PyCapsuleMethods,exceptions::PyValueError};
    if capsule.name()? != Some(CAPSULE_NAME) || capsule.pointer().is_null() {
        return Err(PyValueError::new_err("expected a versioned native service capsule"));
    }
    // The named capsule advertises the C table contract. Retaining the capsule
    // also retains the provider's destructor/code lifetime alongside the table.
    // Do not form a full Rust reference before validating the C prefix size.
    unsafe {NativeService::import_raw(capsule.pointer().cast::<ServiceV2>(),Arc::new(capsule.clone().unbind()))}.map_err(PyValueError::new_err)
}

/// Destroy a Rust-only exported service from a Python capsule. CPython may
/// release a retained capsule after Py_IsInitialized became false; entering
/// Python there would abort the interpreter. Normal destruction releases GIL.
#[cfg(feature="python")]
pub fn drop_capsule_service(service:ExportedService) {
    use crate::bindings::python::PythonBoundary as _;
    if unsafe {pyo3::ffi::Py_IsInitialized()}==0 {drop(service);}
    else {crate::bindings::python::with_python(|py|py.without_gil(||drop(service)));}
}
