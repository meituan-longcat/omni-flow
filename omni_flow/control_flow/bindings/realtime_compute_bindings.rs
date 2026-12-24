//! Startup-only typed binding for the independently deployed native realtime
//! numerical service. No factory, Python object or callback enters its owner.
use omni_flow_realtime_media::provider::ComputeService;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use omni_native_runtime::service_abi::{ExportedService, CAPSULE_NAME};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyCapsule};
use std::sync::Arc;
#[pyclass(name = "RealtimeMediaComputeService", frozen)]
struct NativeCompute {
    inner: Arc<ComputeService>,
}
#[pymethods]
impl NativeCompute {
    #[new]
    #[pyo3(signature=(assets_json,*,playback=None))]
    fn new(
        py: Python<'_>,
        assets_json: &str,
        playback: Option<&Bound<'_, PyCapsule>>,
    ) -> PyResult<Self> {
        let configuration: serde_json::Value = serde_json::from_str(assets_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let playback = playback
            .map(omni_native_runtime::bindings::service_abi::import_capsule)
            .transpose()?;
        py.without_gil(move || ComputeService::new(configuration, playback))
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
    fn statistics(&self) -> PyResult<String> {
        self.inner
            .statistics()
            .map(|value| value.to_string())
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
    fn native_service<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        PyCapsule::new_with_destructor(
            py,
            ExportedService::new(self.inner.clone()),
            Some(CAPSULE_NAME.to_owned()),
            |service, _| omni_native_runtime::bindings::service_abi::drop_capsule_service(service),
        )
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeCompute>()
}
