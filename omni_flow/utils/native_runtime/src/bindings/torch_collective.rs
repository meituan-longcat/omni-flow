//! Startup extraction and thin await adapters. No Python collective or callback.
use crate::torch_collective::{Group, Identity};
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyBytes, PyCapsule},
};
use std::sync::Arc;
#[pyclass(name = "NativeCollectiveGroup")]
pub struct NativeCollectiveGroup {
    inner: Arc<Group>,
}
#[pymethods]
impl NativeCollectiveGroup {
    #[new]
    #[pyo3(signature=(cpu_group,members,rank,library=None,max_pending=4096))]
    fn new(
        cpu_group: &Bound<'_, PyAny>,
        members: Vec<i64>,
        rank: usize,
        library: Option<String>,
        max_pending: usize,
    ) -> PyResult<Self> {
        let env_override = std::env::var("OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY")
            .ok()
            .filter(|value| !value.is_empty());
        let path = library
            .as_deref()
            .or(env_override.as_deref())
            .unwrap_or(env!("OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY"));
        let inner = unsafe {
            Group::bind_python(
                cpu_group.as_ptr().cast(),
                Identity { rank, members },
                std::path::Path::new(path),
                max_pending,
            )
        }
        .map_err(|e| PyRuntimeError::new_err(e.message))?;
        // Startup-only lookup of libtorch's existing membership registration.
        // This is neither a collective nor a per-request Python dependency.
        let actual = cpu_group
            .py()
            .import("torch.distributed")?
            .getattr("get_process_group_ranks")?
            .call1((cpu_group,))?
            .extract::<Vec<i64>>()?;
        if actual != inner.identity.members {
            return Err(PyRuntimeError::new_err(
                "declared members differ from original registered process group",
            ));
        }
        Ok(Self { inner })
    }
    #[getter]
    fn rank(&self) -> usize {
        self.inner.identity.rank
    }
    #[getter]
    fn members(&self) -> Vec<i64> {
        self.inner.identity.members.clone()
    }
    fn export_service<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        PyCapsule::new_with_destructor(
            py,
            self.inner.export(),
            Some(crate::service_abi::CAPSULE_NAME.to_owned()),
            |service, _| super::service_abi::drop_capsule_service(service),
        )
    }
    /// SDK parameter/await adapter only. Production Rust callers import the
    /// exported service with CollectiveClient; this does not run Python IO.
    fn all_gather_bytes_async(
        &self,
        py: Python<'_>,
        sequence: u64,
        payload: Vec<u8>,
    ) -> PyResult<Py<PyAny>> {
        let receipt = self
            .inner
            .submit(1, sequence, payload)
            .map_err(|e| PyRuntimeError::new_err(e.message))?;
        let ranks = self.inner.identity.members.len();
        super::future::owned_future_to_python(
            py,
            async move {
                let bytes = receipt
                    .observe(true)
                    .await
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| "collective receipt absent".to_owned())?
                    .map_err(|e| e.message)?;
                let mut source = bytes.as_slice();
                let mut rows = Vec::with_capacity(ranks);
                for _ in 0..ranks {
                    let head = source
                        .get(..8)
                        .ok_or_else(|| "truncated rank length".to_owned())?;
                    let count = usize::try_from(u64::from_le_bytes(head.try_into().unwrap()))
                        .map_err(|_| "rank length overflow".to_owned())?;
                    source = &source[8..];
                    let row = source
                        .get(..count)
                        .ok_or_else(|| "truncated rank bytes".to_owned())?;
                    rows.push(row.to_vec());
                    source = &source[count..];
                }
                if !source.is_empty() {
                    return Err("trailing rank data".into());
                }
                Ok(rows)
            },
            |rows: Vec<Vec<u8>>, py| {
                let rows = rows
                    .iter()
                    .map(|row| PyBytes::new(py, row))
                    .collect::<Vec<_>>();
                Ok(pyo3::types::PyList::new(py, rows)?.into_any().unbind())
            },
            |error: String| PyRuntimeError::new_err(error),
        )
    }
    fn all_reduce_max_i64_async(
        &self,
        py: Python<'_>,
        sequence: u64,
        values: Vec<i64>,
    ) -> PyResult<Py<PyAny>> {
        let bytes = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let size = bytes.len();
        let receipt = self
            .inner
            .submit(2, sequence, bytes)
            .map_err(|e| PyRuntimeError::new_err(e.message))?;
        super::future::owned_future_to_python(
            py,
            async move {
                let bytes = receipt
                    .observe(true)
                    .await
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| "collective receipt absent".to_owned())?
                    .map_err(|e| e.message)?;
                if bytes.len() != size {
                    return Err("native MAX result shape differs".into());
                }
                Ok(bytes
                    .chunks_exact(8)
                    .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
                    .collect::<Vec<_>>())
            },
            |values: Vec<i64>, py| Ok(pyo3::types::PyList::new(py, values)?.into_any().unbind()),
            |error: String| PyRuntimeError::new_err(error),
        )
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeCollectiveGroup>()
}
