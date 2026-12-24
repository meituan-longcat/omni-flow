//! A direct, immutable codec owner: no worker, queue, cache or streaming cursor.
use omni_flow_compute_entry::tokenizer::RequestCodec;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::{PyRuntimeError, PyTypeError, PyValueError}, prelude::*, types::{PyBool, PyDict, PyInt, PyList, PyTuple}};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::RwLock;

const SCHEMA: &str = "omni.encode-decode-tokenizer/v1";
struct Asset {
    codec: RequestCodec,
    cleanup: bool,
    cleanup_for_bpe: bool,
}
fn exact_keys(value: &Value, keys: &[&str]) -> bool {
    value.as_object().is_some_and(|m| m.len() == keys.len() && keys.iter().all(|k| m.contains_key(*k)))
}
impl Asset {
    fn parse(encoded: &str, source: Option<&str>, options: Option<&str>) -> Result<Self, String> {
        let envelope: Value = serde_json::from_str(encoded).map_err(|e| e.to_string())?;
        if !exact_keys(&envelope, &["payload_json", "sha256"]) { return Err("invalid tokenizer asset envelope".into()); }
        // Hash the producer's exact UTF-8 bytes; never reserialize across languages.
        let payload_json = envelope["payload_json"].as_str().ok_or("payload_json must be a string")?;
        let digest = format!("{:x}", Sha256::digest(payload_json.as_bytes()));
        if envelope["sha256"].as_str() != Some(digest.as_str()) { return Err("tokenizer asset digest mismatch".into()); }
        let payload: Value = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
        if !exact_keys(&payload, &["schema", "capabilities", "tokenizer_json", "defaults", "provenance"])
            || payload["schema"] != SCHEMA || payload["capabilities"] != json!(["encode", "decode"]) {
            return Err("unsupported tokenizer asset schema/capabilities".into());
        }
        let defaults = &payload["defaults"];
        if !exact_keys(defaults, &["add_special_tokens", "skip_special_tokens", "clean_up_tokenization_spaces", "cleanup_for_bpe"])
            || defaults.as_object().unwrap().values().any(|v| !v.is_boolean())
            || defaults["add_special_tokens"] != true || defaults["skip_special_tokens"] != false {
            return Err("invalid tokenizer asset defaults".into());
        }
        let provenance = &payload["provenance"];
        if !provenance.is_object() { return Err("invalid tokenizer asset provenance".into()); }
        if source.is_some_and(|s| provenance["source"].as_str() != Some(s)) {
            return Err("tokenizer asset source does not match declared consumer source".into());
        }
        if let Some(options) = options {
            let expected: Value = serde_json::from_str(options).map_err(|e| e.to_string())?;
            if provenance["loader_options"] != expected { return Err("tokenizer asset loader options do not match consumer".into()); }
        }
        let codec = RequestCodec::new(payload["tokenizer_json"].as_str().ok_or("tokenizer_json must be a string")?, None, None)?;
        Ok(Self { codec, cleanup: defaults["clean_up_tokenization_spaces"].as_bool().unwrap(), cleanup_for_bpe: defaults["cleanup_for_bpe"].as_bool().unwrap() })
    }
}

#[pyclass]
pub struct FrozenTokenizer {
    pid: u32,
    // Calls hold shared read leases through physical CPU completion. close
    // takes the exclusive write lease without the GIL, then drops the codec.
    asset: RwLock<Option<Asset>>,
}
fn no_kwargs(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    if kwargs.is_some_and(|v| !v.is_empty()) { return Err(PyValueError::new_err("unsupported native tokenizer options")); }
    Ok(())
}
impl FrozenTokenizer {
    fn check_pid(&self) -> PyResult<()> {
        // This must precede *every* mutex access: fork may inherit a held lock.
        if self.pid != std::process::id() { return Err(PyRuntimeError::new_err("frozen tokenizer cannot be inherited after fork")); }
        Ok(())
    }
    fn run(&self, py: Python<'_>, job: Value) -> PyResult<Value> {
        self.check_pid()?;
        py.without_gil(|| {
            let state = self.asset.read().map_err(|_| PyRuntimeError::new_err("tokenizer owner poisoned"))?;
            let asset = state.as_ref().ok_or_else(|| PyRuntimeError::new_err("frozen tokenizer is closed"))?;
            let mut job = job;
            if job.get("decode_ids").is_some() {
                if job["clean_up_tokenization_spaces"].is_null() { job["clean_up_tokenization_spaces"] = asset.cleanup.into(); }
                job["cleanup_for_bpe"] = asset.cleanup_for_bpe.into();
            }
            asset.codec.process(&job).map_err(PyValueError::new_err)
        })
    }
}
#[pymethods]
impl FrozenTokenizer {
    #[new]
    fn new(py: Python<'_>, asset_json: String) -> PyResult<Self> {
        let asset = py.without_gil(|| Asset::parse(&asset_json, None, None)).map_err(PyValueError::new_err)?;
        Ok(Self { pid: std::process::id(), asset: RwLock::new(Some(asset)) })
    }
    #[staticmethod]
    #[pyo3(signature = (path, expected_source=None, expected_loader_options_json=None))]
    fn from_file(py: Python<'_>, path: String, expected_source: Option<String>, expected_loader_options_json: Option<String>) -> PyResult<Self> {
        let asset = py.without_gil(|| {
            let bytes = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
            Asset::parse(&bytes, expected_source.as_deref(), expected_loader_options_json.as_deref())
        }).map_err(PyValueError::new_err)?;
        Ok(Self { pid: std::process::id(), asset: RwLock::new(Some(asset)) })
    }
    #[pyo3(signature = (text, *, add_special_tokens=true, **kwargs))]
    fn encode(&self, py: Python<'_>, text: String, add_special_tokens: bool, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<u32>> {
        no_kwargs(kwargs)?;
        let result = self.run(py, json!({"text":text,"add_special_tokens":add_special_tokens}))?;
        serde_json::from_value(result["input_ids"].clone()).map_err(|e| PyValueError::new_err(e.to_string()))
    }
    #[pyo3(signature = (token_ids, *, skip_special_tokens=false, clean_up_tokenization_spaces=None, **kwargs))]
    fn decode(&self, py: Python<'_>, token_ids: &Bound<'_, PyAny>, skip_special_tokens: bool, clean_up_tokenization_spaces: Option<bool>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<String> {
        no_kwargs(kwargs)?;
        if !token_ids.is_instance_of::<PyList>() && !token_ids.is_instance_of::<PyTuple>() { return Err(PyTypeError::new_err("decode requires a sequence of uint32 token IDs")); }
        let mut ids = Vec::new();
        for item in token_ids.try_iter()? {
            let item = item?;
            if item.is_instance_of::<PyBool>() || !item.is_instance_of::<PyInt>() { return Err(PyTypeError::new_err("decode requires uint32 token IDs")); }
            ids.push(item.extract::<u32>().map_err(|_| PyTypeError::new_err("decode requires uint32 token IDs"))?);
        }
        let result = self.run(py, json!({"decode_ids":ids,"skip_special_tokens":skip_special_tokens,"clean_up_tokenization_spaces":clean_up_tokenization_spaces}))?;
        result["text"].as_str().map(str::to_owned).ok_or_else(|| PyValueError::new_err("codec returned no decoded text"))
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        if self.pid != std::process::id() { return Ok(()); }
        py.without_gil(|| {
            self.asset.write().map_err(|_| PyRuntimeError::new_err("tokenizer owner poisoned"))?.take();
            Ok(())
        })
    }
    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.check_pid()?;
        let owner: &Self = &slf;
        slf.py().without_gil(|| {
            if owner.asset.read().map_err(|_| PyRuntimeError::new_err("tokenizer owner poisoned"))?.is_none() {
                return Err(PyRuntimeError::new_err("frozen tokenizer is closed"));
            }
            Ok(())
        })?;
        Ok(slf)
    }
    fn __exit__(&self, py: Python<'_>, _ty: &Bound<'_, PyAny>, _value: &Bound<'_, PyAny>, _traceback: &Bound<'_, PyAny>) -> PyResult<()> { self.close(py) }
}
