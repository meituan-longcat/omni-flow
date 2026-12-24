//! Independent, native implementation of Omni Flow's token-path control flow.
//!
//! Historical assertion fixtures live under tests/fixtures/reference_cases.
//! The optional Python feature exposes SDK bindings from bindings/.
pub mod discovery;
pub mod execution;
pub mod extensions;
pub mod graph;
pub mod hyperparams;
pub mod observability;
pub mod protocol;
pub mod roles;
pub mod runtime;
pub mod support;
pub mod transport;

#[cfg(feature = "python")]
mod bindings;
#[cfg(feature = "python")]
pub(crate) use bindings::*;
#[cfg(feature = "python")]
pub use bindings::{python_lease, python_lease_mailbox};
#[cfg(feature = "python")]
pub use bindings::python_protocol::from_python as decode_python_dto;

mod error;
pub use error::{Error, Result, SdkErrorPayload};

pub(crate) fn nonempty(value: &str, name: &str) -> Result<()> {
    if value.is_empty() {
        return Err(Error::Protocol(format!(
            "{name} must be a non-empty string"
        )));
    }
    Ok(())
}

pub(crate) fn random_hex_id() -> Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|error| Error::Runtime(error.to_string()))?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

/// Install bindings into the statically linked application extension.
#[cfg(feature = "python")]
pub fn register_python(py: pyo3::Python<'_>, module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    python::register_python(py, module)
}
