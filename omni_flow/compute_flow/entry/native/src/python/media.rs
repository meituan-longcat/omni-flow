//! Thin Python SDK binding to the same media IO used by native HTTP routes.
use omni_native_runtime::bindings::future::{bound_owned_future_to_python, NativeCompletionPort};
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use std::collections::HashMap;

pub(crate) fn media_part<'py>(
    py: Python<'py>,
    part: &serde_json::Value,
) -> PyResult<Bound<'py, PyDict>> {
    let kind = part["type"].as_str().expect("native media kind");
    let url = part[kind]["url"].as_str().expect("native media URL");
    let content = PyDict::new(py);
    content.set_item("url", url)?;
    let row = PyDict::new(py);
    row.set_item("type", kind)?;
    row.set_item(kind, content)?;
    Ok(row)
}

// Local typed configuration conversion only. MIME/home semantics and all IO
// remain in DefaultMediaPolicy and its original validate/load implementation.
fn capture_policy(value: &Bound<'_, PyAny>) -> PyResult<crate::http_media::DefaultMediaPolicy> {
    let fields = value.downcast::<PyDict>()?;
    for key in fields.keys().iter() {
        let key: String = key.extract()?;
        if !matches!(key.as_str(), "types" | "suffixes" | "encodings" | "homes") {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown default media policy field: {key}")));
        }
    }
    let required = |key: &str| fields.get_item(key)?.ok_or_else(||
        pyo3::exceptions::PyValueError::new_err(format!("missing default media policy field: {key}")));
    Ok(crate::http_media::DefaultMediaPolicy {
        types: required("types")?.extract()?, suffixes: required("suffixes")?.extract()?,
        encodings: required("encodings")?.extract()?, homes: required("homes")?.extract()?,
    })
}

#[pyfunction]
#[pyo3(signature=(event_loop,port,candidates,types=None,default_mime=None,default_policy=None))]
fn load_entry_media_async(
    py: Python<'_>,
    event_loop: Py<PyAny>,
    port: &NativeCompletionPort,
    candidates: Vec<String>,
    types: Option<HashMap<String, String>>,
    default_mime: Option<String>,
    default_policy: Option<&Bound<'_,PyAny>>,
) -> PyResult<Py<PyAny>> {
    let policy:Option<crate::http_media::DefaultMediaPolicy>=default_policy.map(capture_policy).transpose()?;
    if let Some(policy)=&policy {
        if types.as_ref().is_some_and(|types|!types.is_empty()) || default_mime.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err("default media policy and explicit media types are mutually exclusive"));
        }
        policy.validate().map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    }
    let policy=policy.map(std::sync::Arc::new);
    bound_owned_future_to_python(
        py,
        event_loop,
        port,
        async move {match policy {
            Some(policy)=>crate::http_media::load_default(candidates,policy).await,
            None=>crate::http_media::load_with_default(candidates,types.unwrap_or_default(),default_mime).await,
        }},

        |parts, py| {
            let result = PyList::empty(py);
            for part in parts {
                result.append(media_part(py, &part)?)?;
            }
            Ok(result.into_any().unbind())
        },
        |error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()),
        || Ok(()),
    )
}
#[pyfunction]
#[pyo3(signature=(height, width, spec_json))]
fn compute_modality_token_len(height: u32, width: u32, spec_json: &str) -> PyResult<usize> {
    let spec: crate::media_layout::MediaLayoutSpec = serde_json::from_str(spec_json)
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
    spec.compute_token_len(height, width)
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
}

#[pyfunction]
#[pyo3(signature=(image_bytes, spec_json))]
fn compute_image_token_len_from_bytes(image_bytes: &[u8], spec_json: &str) -> PyResult<Option<usize>> {
    let spec: crate::media_layout::MediaLayoutSpec = serde_json::from_str(spec_json)
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
    if !spec.needs_image_dimensions() {
        let tokens = spec
            .compute_token_len(1, 1)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        return Ok(Some(tokens));
    }
    let Some((height, width)) =
        crate::media_layout::image_dimensions_from_bytes(image_bytes, spec.apply_exif_orientation())
    else {
        return Ok(None);
    };
    spec.compute_token_len(height, width)
        .map(Some)
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
}

#[pyfunction]
#[pyo3(signature=(seed, processor_signature=""))]
fn compute_modality_hash_id(seed: &str, processor_signature: &str) -> u32 {
    crate::media_layout::compute_modality_hash_id(seed, processor_signature)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(load_entry_media_async, module)?)?;
    module.add_function(wrap_pyfunction!(compute_modality_token_len, module)?)?;
    module.add_function(wrap_pyfunction!(compute_image_token_len_from_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(compute_modality_hash_id, module)?)
}
