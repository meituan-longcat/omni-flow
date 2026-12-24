//! Python adapter for the shared native CUDA stream reader.
pub use crate::cuda_stream::*;
use std::{collections::HashMap, path::Path};
#[cfg(feature="python")]
mod python {
    use super::*;
    use crate::bindings::python::PythonBoundary as _;
    use pyo3::{prelude::*,exceptions::PyRuntimeError};
    /// Thin access to the same native TLS reader used by Rust lifecycle owners.
    #[pyclass(name="NativeCudaStreams")]
    pub struct Streams {reader:CudaStreams,devices:Vec<u32>}
    impl Streams {
        pub fn reader(&self)->CudaStreams {self.reader.clone().with_devices(self.devices.clone())}
        pub fn from_reader(reader:CudaStreams)->Self {Self {devices:reader.bound_devices().to_vec(),reader}}
    }
    #[pymethods]
    impl Streams {
        #[new]
        fn new(py:Python<'_>,library:String,devices:Vec<u32>)->PyResult<Self> {
            let reader=py.without_gil(||CudaStreams::load(Path::new(&library))).map_err(PyRuntimeError::new_err)?;
            Ok(Self {reader,devices})
        }
        fn capture(&self,py:Python<'_>)->PyResult<HashMap<u32,u64>> {
            py.without_gil(||self.reader.capture(&self.devices)).map_err(PyRuntimeError::new_err)
        }
        fn current(&self,py:Python<'_>,device:u32)->PyResult<u64> {
            let values=py.without_gil(||self.reader.capture(&[device])).map_err(PyRuntimeError::new_err)?;
            Ok(values[&device])
        }
    }
    pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<Streams>()}
}
#[cfg(feature="python")]
pub use python::{register,Streams};
