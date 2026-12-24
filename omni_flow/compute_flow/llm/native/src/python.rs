//! Same-crate compute binding. Python contributes tensor metadata and owners;
//! all MM IO and completion are original Rust owned Futures.
use crate::slot::{Plan, SlotSource, SlotWorker};
use crate::slot_owner::SlotOwner;
use omni_flow_data_flow_v2::{core::layout::DType, DataFlowError};
use omni_native_runtime::bindings::{
    future::{bound_owned_future_to_python, NativeCompletionPort},
    python::{with_python, PythonBoundary},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use std::{path::PathBuf, sync::Arc};
fn error(error: DataFlowError) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
struct TensorOwner(Option<Py<PyAny>>);
impl Drop for TensorOwner {
    fn drop(&mut self) {
        if let Some(tensor) = self.0.take() {
            if unsafe { pyo3::ffi::Py_IsInitialized() } == 0 {
                std::mem::forget(tensor);
            } else {
                with_python(|py| drop(tensor.into_bound(py)));
            }
        }
    }
}
#[pyclass(name = "NativeSlotWorker")]
struct Worker {
    inner: Arc<SlotWorker>,
}
#[pyclass(name = "NativeSlotRequest")]
struct Request {
    inner: Arc<SlotOwner>,
}
#[pymethods]
impl Worker {
    #[new]
    #[pyo3(signature=(socket,capacity_bytes,device=None))]
    fn new(
        py: Python<'_>,
        socket: PathBuf,
        capacity_bytes: usize,
        device: Option<u32>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: py
                .without_gil(|| SlotWorker::new(socket, device, capacity_bytes))
                .map_err(error)?,
        })
    }
    #[getter]
    fn capabilities(&self) -> &'static str {
        "dense_streaming_multi_field_accepted_prefix_v2"
    }
    fn admit_async(
        &self,
        py: Python<'_>,
        rid: &str,
        request: &[u8],
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        self.inner.check_process().map_err(error)?;
        if rid.is_empty() {
            return Err(PyValueError::new_err(
                "slot request identity must be nonempty",
            ));
        }
        let plan: Plan =
            serde_json::from_slice(request).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let worker = self.inner.clone();
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { worker.admit(plan).await },
            |request, py| {
                Ok(Py::new(
                    py,
                    Request {
                        inner: SlotOwner::new(request),
                    },
                )?
                .into_any())
            },
            error,
            || Ok(()),
        )
    }
}
#[pymethods]
impl Request {
    #[pyo3(signature=(output_name,logical_start,tensor,stream=None))]
    fn submit_tensor(
        &self,
        py: Python<'_>,
        output_name: &str,
        logical_start: usize,
        tensor: Py<PyAny>,
        stream: Option<u64>,
    ) -> PyResult<()> {
        self.inner.check_process().map_err(error)?;
        let source = tensor.bind(py);
        if !source.is_instance(&py.import("torch")?.getattr("Tensor")?)? {
            return Err(PyValueError::new_err("slot source must be a torch tensor"));
        }
        if !source.call_method0("is_contiguous")?.extract::<bool>()?
            || source.call_method0("is_conj")?.extract::<bool>()?
            || source.call_method0("is_neg")?.extract::<bool>()?
        {
            return Err(PyValueError::new_err(
                "slot v1 requires contiguous resolved tensor storage",
            ));
        }
        let dtype = match source.getattr("dtype")?.str()?.to_str()? {
            "torch.bool" => DType::Bool,
            "torch.uint8" => DType::U8,
            "torch.int8" => DType::I8,
            "torch.uint16" => DType::U16,
            "torch.int16" => DType::I16,
            "torch.uint32" => DType::U32,
            "torch.int32" => DType::I32,
            "torch.uint64" => DType::U64,
            "torch.int64" => DType::I64,
            "torch.float16" => DType::F16,
            "torch.bfloat16" => DType::Bf16,
            "torch.float32" => DType::F32,
            "torch.float64" => DType::F64,
            _ => return Err(PyValueError::new_err("slot source dtype unsupported")),
        };
        let shape: Vec<usize> = source.getattr("shape")?.extract()?;
        let bytes = shape
            .iter()
            .try_fold(dtype.bytes() as usize, |n, d| n.checked_mul(*d))
            .ok_or_else(|| PyValueError::new_err("slot source bytes overflow"))?;
        let address = source.call_method0("data_ptr")?.extract()?;
        let device = source.getattr("device")?;
        let device_label = device.str()?;
        let parsed_device = omni_native_runtime::accelerator::ComputeDevice::parse(
            device_label.to_str()?,
            None,
        )
        .map_err(|_| PyValueError::new_err("slot source device unsupported"))?;
        let ordinal = parsed_device.accelerator_ordinal();
        let backing = Arc::new(TensorOwner(Some(tensor)));
        let source = SlotSource {
            address,
            bytes,
            dtype,
            shape,
            ordinal,
            stream,
            backing: backing.clone(),
        };
        // Native enqueue runs synchronously on this exact compute thread with
        // GIL released. No event loop, worker or Python copy callback intervenes.
        let result = py
            .without_gil(|| {
                self.inner.with_submission(|request| unsafe {
                    request.submit(output_name, logical_start, source)
                })
            })
            .map_err(error);
        // Error paths may drop the source while the native request lock is held.
        // Retain this guard until after unlock so Python destructors can reenter.
        drop(backing);
        result
    }
    fn drain_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        self.inner.check_process().map_err(error)?;
        let receipt = self.inner.drain().map_err(error)?;
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                receipt
                    .observe(true)
                    .await
                    .map_err(|error| DataFlowError::Quarantined(error.to_string()))?
                    .ok_or_else(|| {
                        DataFlowError::Quarantined("slot drain completion absent".into())
                    })?
                    .map_err(|error| DataFlowError::Quarantined(error.to_string()))
            },
            |receipt, py| {
                Ok(PyBytes::new(
                    py,
                    &serde_json::to_vec(&receipt)
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
                )
                .unbind()
                .into_any())
            },
            error,
            || Ok(()),
        )
    }
    fn checkpoint_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let receipt = self.inner.checkpoint().map_err(error)?;
        bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                receipt
                    .observe(true)
                    .await
                    .map_err(|error| DataFlowError::Quarantined(error.to_string()))?
                    .ok_or_else(|| {
                        DataFlowError::Quarantined("slot checkpoint completion absent".into())
                    })?
                    .map_err(|error| DataFlowError::Quarantined(error.to_string()))
            },
            |rows, py| {
                Ok(PyBytes::new(
                    py,
                    &serde_json::to_vec(&rows)
                        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
                )
                .unbind()
                .into_any())
            },
            error,
            || Ok(()),
        )
    }
    fn seal_rows(&self, rows: &[u8]) -> PyResult<()> {
        let rows: Vec<crate::slot::ReadyRows> = serde_json::from_slice(rows)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        self.inner
            .with_submission(|request| request.seal_rows(&rows))
            .map_err(error)
    }
    fn cancel(&self) -> PyResult<()> {
        self.inner.cancel().map(|_| ()).map_err(error)
    }
}
#[pymodule]
fn omni_flow_llm_engine(module: &Bound<'_, PyModule>) -> PyResult<()> {
    omni_native_runtime::bindings::future::register(module)?;
    module.add_class::<Worker>()?;
    module.add_class::<Request>()?;
    Ok(())
}
