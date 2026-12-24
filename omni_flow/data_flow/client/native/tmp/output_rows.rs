//! Thin capture of callback metadata. Validation is shared with native callers.
use omni_flow_data_flow_v2::sdk::output_rows::{self, Notification};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
#[pyo3(signature=(packets,fields,expected_start=None))]
pub fn plan_output_rows(
    py: Python<'_>,
    packets: Vec<Bound<'_, PyAny>>,
    fields: Vec<(String, usize)>,
    expected_start: Option<usize>,
) -> PyResult<(usize, usize)> {
    let packets = packets
        .iter()
        .map(|packet| {
            Ok(Notification {
                format: packet.get_item("format")?.extract()?,
                start: packet.get_item("start")?.extract()?,
                end: packet.get_item("end")?.extract()?,
                names: packet.get_item("names")?.extract()?,
            })
        })
        .collect::<PyResult<Vec<_>>>()
        .map_err(|error| {
            PyValueError::new_err(format!("invalid prepared output notification: {error}"))
        })?;
    py.without_gil(|| output_rows::plan(&fields, &packets, expected_start))
        .map(|range| (range.start, range.end))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
