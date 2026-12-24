//! Startup/legacy adapter only; native factories use input_assembly directly.
use omni_flow_llm_engine::input_assembly::{assemble, Segment, Tokens};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{prelude::*, exceptions::PyValueError};

#[derive(FromPyObject)]
enum Ids { Scalar(i128), Aligned(Vec<i128>) }
#[pyfunction]
fn assemble_modality_input(py: Python<'_>, template: Vec<i128>,
    segments: Vec<(i128, i128, i128, Ids, Ids)>, count: i128,
) -> PyResult<(Vec<i128>, Vec<i128>, Vec<(usize, usize)>, Vec<usize>)> {
    let count = usize::try_from(count)
        .map_err(|_| PyValueError::new_err("join_input modality count mismatch"))?;
    let segments = segments.into_iter().map(|(offset, length, rows, models, hashes)| {
        let offset = usize::try_from(offset)
            .map_err(|_| PyValueError::new_err("join_input invalid/overlapping source span"))?;
        let length = usize::try_from(length)
            .map_err(|_| PyValueError::new_err("join_input invalid/overlapping source span"))?;
        let rows = usize::try_from(rows)
            .map_err(|_| PyValueError::new_err("join_input invalid embedding row count"))?;
        let tokens = match (models, hashes) {
            (Ids::Scalar(model), Ids::Scalar(hash)) => Tokens::Scalar { model, hash },
            (Ids::Aligned(models), Ids::Aligned(hashes)) => Tokens::Aligned { models, hashes },
            _ => return Err(PyValueError::new_err("join_input token and hash layouts differ")),
        };
        Ok(Segment { offset, length, rows, tokens })
    }).collect::<PyResult<Vec<_>>>()?;
    let result = py.without_gil(|| assemble(&template, &segments, count))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((result.models, result.hashes, result.ranges, result.order))
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(assemble_modality_input, module)?)
}
