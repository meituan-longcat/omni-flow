//! Entry-domain Python adapters. The framework extension only composes registration.
mod media;
mod realtime;

pub fn register(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    media::register(module)?;
    realtime::register(module)
}
