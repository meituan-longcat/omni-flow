//! Startup exports for an explicitly resource-free native Data Flow provider.
//! This is shared production SDK capability, independent of benchmark fixtures.
use omni_flow_data_flow_v2::sdk::bridge::{ClientBridge,NoPhysicalResources,RequestScopeKind};
use omni_native_runtime::{bindings::{python::PythonBoundary as _,service_abi::{import_capsule,drop_capsule_service}},service_abi::ExportedService};
use pyo3::{exceptions::PyTypeError,prelude::*,types::PyCapsule};

fn capsule<'py>(py:Python<'py>,service:ExportedService)->PyResult<Bound<'py,PyCapsule>> {
    PyCapsule::new_with_destructor(py,service,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),|service,_|drop_capsule_service(service))
}
#[pyclass(name="NoPhysicalResources",module="omni_flow.control_flow._native")]
struct PythonNoPhysicalResources;
#[pymethods]
impl PythonNoPhysicalResources {
    #[new]
    fn new()->Self {Self}
    fn request_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,PyCapsule>> {
        capsule(py,NoPhysicalResources::request_service())
    }
    fn cleanup_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,PyCapsule>> {
        capsule(py,NoPhysicalResources::cleanup_service())
    }
    fn global_params_final_handle(&self) {}
}
/// Local value adaptation is not MM IO. Reject every wire resource boundary
/// without changing local tuple/container identity; never invoke a Python MM fallback.
#[pyfunction]
fn resource_free_values(values:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
    fn validate(value:&Bound<'_,PyAny>,depth:usize)->PyResult<()> {
        use pyo3::types::{PyBool,PyDict,PyFloat,PyInt,PyList,PyString,PyTuple};
        if depth>64 {return Err(PyTypeError::new_err("inline values must be finite acyclic JSON"));}
        if value.is_none() || value.is_exact_instance_of::<PyBool>()
            || value.is_exact_instance_of::<PyInt>() || value.is_exact_instance_of::<PyFloat>()
            || value.is_exact_instance_of::<PyString>() {return Ok(());}
        if let Ok(items)=value.downcast_exact::<PyList>() {
            for item in items.iter() {validate(&item,depth+1)?;}
            return Ok(());
        }
        if let Ok(items)=value.downcast_exact::<PyTuple>() {
            for item in items.iter() {validate(&item,depth+1)?;}
            return Ok(());
        }
        if let Ok(items)=value.downcast_exact::<PyDict>() {
            for (key,item) in items.iter() {
                if !key.is_exact_instance_of::<PyString>() {return Err(PyTypeError::new_err("inline mapping keys must be strings"));}
                validate(&item,depth+1)?;
            }
            return Ok(());
        }
        Err(PyTypeError::new_err("inline-only native resource provider requires plain JSON values"))
    }
    validate(values,0)?;
    let fields:crate::runtime::models::Fields=crate::python_protocol::from_python(values)?;
    if crate::python_payload::has_inbound_boundary(&fields) {
        return Err(PyTypeError::new_err("inline-only native resource provider cannot materialize tensor, media or opaque resources"));
    }
    Ok(values.clone().unbind())
}
/// Negotiate once at startup using the actual provider's native descriptor.
/// Neither a Python type name nor an overridable boolean can waive MM waits.
pub(crate) fn request_scope_kind(py:Python<'_>,memory:&Bound<'_,PyAny>)->PyResult<RequestScopeKind> {
    let factory=memory.getattr("native_request_service")
        .map_err(|_|PyTypeError::new_err("request admission requires a native request service"))?;
    let exported=factory.call0()?;
    if exported.is_none() {return Err(PyTypeError::new_err("request admission requires a native request service"));}
    let service=import_capsule(exported.downcast()?)?;
    service.require_native_framework("request resource capabilities",false).map_err(PyTypeError::new_err)?;
    let bridge=ClientBridge::new(service);
    py.without_gil(||omni_native_runtime::task::block_on(bridge.request_binding()))
        .map(|binding|binding.scope_kind()).map_err(|error|PyTypeError::new_err(format!("native resource capabilities: {error}")))
}
#[pyfunction]
fn memory_has_physical_resources(py:Python<'_>,memory:&Bound<'_,PyAny>)->PyResult<bool> {
    request_scope_kind(py,memory).map(|scope|scope!=RequestScopeKind::NoPhysicalResourcesV1)
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<PythonNoPhysicalResources>()?;
    module.add_function(wrap_pyfunction!(resource_free_values,module)?)?;
    module.add_function(wrap_pyfunction!(memory_has_physical_resources,module)?)
}
