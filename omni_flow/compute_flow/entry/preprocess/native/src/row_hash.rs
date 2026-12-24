//! Hash ordered, fixed-width row fields without per-row Python conversions.
//! Callers supply immutable byte snapshots, not borrowed mutable tensor memory.
use blake2::{Blake2bVar, digest::{Update, VariableOutput}};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{prelude::*, exceptions::PyValueError, types::PyBytes};

/// Each field is (packed bytes, bytes per row, optional one-byte-per-row mask).
/// A nonzero mask includes that field. Output is row-major digest bytes.
#[pyfunction]
#[pyo3(signature = (rows, fields, digest_size=32))]
pub fn hash_rows_blake2b(
    py: Python<'_>, rows: usize,
    fields: Vec<(Py<PyBytes>, usize, Option<Py<PyBytes>>)>,
    digest_size: usize,
) -> PyResult<Py<PyBytes>> {
    if !(1..=64).contains(&digest_size) {
        return Err(PyValueError::new_err("digest_size must be between 1 and 64"));
    }
    let size = rows.checked_mul(digest_size)
        .ok_or_else(|| PyValueError::new_err("digest output size overflow"))?;
    let mut inputs = Vec::with_capacity(fields.len());
    for (data, width, mask) in &fields {
        let data = data.bind(py).as_bytes();
        let mask = mask.as_ref().map(|m| m.bind(py).as_bytes());
        if *width == 0 || rows.checked_mul(*width) != Some(data.len())
            || mask.is_some_and(|m| m.len() != rows)
        {
            return Err(PyValueError::new_err("row field or mask coverage mismatch"));
        }
        inputs.push((data, *width, mask));
    }
    // PyBytes is immutable and its owning references outlive this call. No
    // Python callback, tensor pointer or resource lease crosses the GIL release.
    let output = py.without_gil(|| -> PyResult<Vec<u8>> {
        let mut output = Vec::new();
        output.try_reserve_exact(size)
            .map_err(|_| PyValueError::new_err("digest output allocation failed"))?;
        output.resize(size, 0);
        for (row, digest) in output.chunks_exact_mut(digest_size).enumerate() {
            let mut hasher = Blake2bVar::new(digest_size).unwrap();
            for (data, width, mask) in &inputs {
                if mask.is_none_or(|mask| mask[row] != 0) {
                    hasher.update(&data[row * width..(row + 1) * width]);
                }
            }
            hasher.finalize_variable(digest).unwrap();
        }
        Ok(output)
    })?;
    Ok(PyBytes::new(py, &output).unbind())
}
