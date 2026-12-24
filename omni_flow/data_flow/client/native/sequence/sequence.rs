//! Native scalar sequence IDs and preload handle bindings.
use crate::client::{error, Client};
use omni_flow_data_flow_v2::sdk::preload::NativePreload;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::Arc;

/// Immutable local scalar projection. Keep canonical 128-bit identities native;
/// slicing materializes only the requested boundary.
#[pyclass(name = "NativeSequenceIds", frozen)]
pub(crate) struct SequenceIds {
    pub(crate) values: omni_flow_data_flow_v2::global_param::sequence::identity::IdentityRows,
}
impl SequenceIds {
    fn length(&self) -> usize {
        self.values.len()
    }
    fn value(&self, index: usize) -> PyResult<i128> {
        Ok(self.values[index])
    }
}
#[pymethods]
impl SequenceIds {
    #[new]
    fn new(rows: crate::value::IntegerRows) -> Self {
        Self { values: rows.0 }
    }
    /// Snapshot a one-dimensional native-endian integer buffer. The Python
    /// exporter owns its storage through the copy; no borrowed pointer escapes.
    #[staticmethod]
    fn from_buffer(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        macro_rules! capture {
            ($scalar:ty) => {
                if let Ok(buffer) = pyo3::buffer::PyBuffer::<$scalar>::get(value) {
                    let format = buffer.format().to_bytes();
                    if matches!(format.first(), Some(b'>' | b'!')) && cfg!(target_endian = "little")
                        || format.first() == Some(&b'<') && cfg!(target_endian = "big")
                    {
                        return Err(PyValueError::new_err(
                            "identity buffer requires native-endian integers",
                        ));
                    }
                    if buffer.dimensions() != 1 {
                        return Err(PyValueError::new_err(
                            "identity buffer must be one-dimensional",
                        ));
                    }
                    let owned = buffer.to_vec(py)?;
                    drop(buffer);
                    return Ok(py.without_gil(move || Self {
                        values: owned.into_iter().map(i128::from).collect::<Vec<_>>().into(),
                    }));
                }
            };
        }
        capture!(i8);
        capture!(u8);
        capture!(i16);
        capture!(u16);
        capture!(i32);
        capture!(u32);
        capture!(i64);
        capture!(u64);
        Err(PyValueError::new_err(
            "identity buffer requires native-endian signed or unsigned integers of 8, 16, 32 or 64 bits",
        ))
    }
    #[staticmethod]
    fn capture_pair(
        py: Python<'_>,
        input_ids: crate::value::IntegerRows,
        hash_ids: crate::value::IntegerRows,
        tail: crate::value::IntegerRows,
    ) -> (Self, Self) {
        py.without_gil(|| {
            let same = hash_ids.0.is_empty() || hash_ids.0 == input_ids.0;
            let extend = |rows: crate::value::IdentityRows| {
                if tail.0.is_empty() {
                    rows
                } else {
                    let mut result = Vec::with_capacity(rows.len() + tail.0.len());
                    result.extend_from_slice(&rows);
                    result.extend_from_slice(&tail.0);
                    result.into()
                }
            };
            let ids = extend(input_ids.0);
            let hashes = if same { ids.clone() } else { extend(hash_ids.0) };
            (Self { values: ids }, Self { values: hashes })
        })
    }
    fn __len__(&self) -> usize {
        self.length()
    }
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(slice) = key.downcast::<pyo3::types::PySlice>() {
            let indices = slice.indices(self.length() as isize)?;
            if indices.start == 0 && indices.step == 1 && indices.slicelength == self.length() {
                return Ok(Py::new(py, Self {
                    values: self.values.clone(),
                })?
                .into_any());
            }
            let values = (0..indices.slicelength)
                .map(|i| self.value((indices.start + i as isize * indices.step) as usize))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(Py::new(py, Self {
                values: values.into(),
            })?
            .into_any());
        }
        let mut index: isize = key.extract()?;
        if index < 0 {
            index += self.length() as isize;
        }
        let index = usize::try_from(index).unwrap_or(usize::MAX);
        if index >= self.length() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "sequence index outside snapshot",
            ));
        }
        let value = self.value(index)?;
        Ok(value.into_pyobject(py)?.into_any().unbind())
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<crate::value::IntegerRows>()
            .is_ok_and(|rows| self.values == rows.0)
    }
    fn tolist(&self) -> PyResult<Vec<i128>> {
        (0..self.length()).map(|i| self.value(i)).collect()
    }
}

#[pyclass(name = "NativePreloadHandle")]
#[derive(Clone)]
pub struct PreloadHandle {
    pub(crate) inner: Arc<NativePreload>,
}
pub(crate) fn create_preload(
    client: &Client,
    py: Python<'_>,
    session: String,
    request: u64,
    target: &str,
) -> PyResult<PreloadHandle> {
    let target = serde_json::from_str(target).map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.without_gil(|| NativePreload::new(client.inner.clone(), session, request, target))
        .map(|inner| PreloadHandle {
            inner: Arc::new(inner),
        })
        .map_err(error)
}
pub(crate) fn create_preload_async(
    client: &Client,
    py: Python<'_>,
    session: String,
    request: u64,
    target: &str,
    event_loop: Py<PyAny>,
    port: &omni_native_runtime::bindings::future::NativeCompletionPort,
) -> PyResult<Py<PyAny>> {
    let target = serde_json::from_str(target).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let client = client.inner.clone();
    omni_native_runtime::bindings::future::bound_owned_future_to_python(
        py,
        event_loop,
        port,
        async move { NativePreload::new_async(client, session, request, target).await },
        |inner, py| {
            Ok(Py::new(py, PreloadHandle {
                inner: Arc::new(inner),
            })?
            .into_any())
        },
        error,
        || Ok(()),
    )
}

#[pymethods]
impl PreloadHandle {
    fn close_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let inner = self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { inner.close_async().await.map(|value| value.to_string()) },
            |value, py| Ok(value.into_pyobject(py)?.into_any().unbind()),
            error,
            || Ok(()),
        )
    }
    fn check(&self, py: Python<'_>) -> PyResult<String> {
        py.without_gil(|| self.inner.check())
            .map(|v| v.to_string())
            .map_err(error)
    }
    fn status_json(&self, py: Python<'_>) -> PyResult<String> {
        py.without_gil(|| self.inner.status())
            .map(|v| v.to_string())
            .map_err(error)
    }
    fn close(&self, py: Python<'_>) -> PyResult<String> {
        py.without_gil(|| self.inner.close())
            .map(|v| v.to_string())
            .map_err(error)
    }
}
