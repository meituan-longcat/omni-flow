//! Python object conversion only. The captured media operation runs without GIL.
use super::*;
use omni_native_runtime::bindings::tree::{Tree, TreeCodec};
use omni_flow_data_flow_v2::sdk::blob::{MediaInput, LocalizedMedia};
use pyo3::types::{PyString, PyTuple};
use std::collections::HashMap;

// Preserve an actual process-local holder, never infer ownership from a URI.
// localize_async revalidates the store/request/reference and retains a distinct
// releasable holder before any native read.
pub(super) fn capture_media_input(value: &Bound<'_, PyAny>, localized: &Bound<'_, PyAny>) -> PyResult<Option<MediaInput>> {
    let Ok(text) = value.downcast::<PyString>() else { return Ok(None); };
    let uri = text.to_str()?;
    if !uri.starts_with("omniflow-media://v2/") { return Ok(None); }
    let holder = if value.is_instance(localized)? {
        Some(value.getattr("_scope")?.extract::<PyRef<'_, NativeBlobScope>>()?.inner.clone())
    } else { None };
    Ok(Some(MediaInput { uri: uri.to_owned(), holder }))
}

pub(super) struct MediaTree { pub tree: Tree, pub inputs: Vec<MediaInput> }
impl MediaTree {
    pub(super) fn capture(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let localized = py.import("omni_flow.data_flow.client.media")?.getattr("LocalizedMediaUri")?;
        let mut inputs = Vec::new();
        let mut indices = HashMap::new();
        let tree = TreeCodec::new(py)?.capture(value, &mut |value| {
            let Ok(text) = value.downcast::<PyString>() else { return Ok(None); };
            let uri = text.to_str()?;
            if !uri.starts_with("omniflow-media://v2/") { return Ok(None); }
            if let Some(index) = indices.get(uri) { return Ok(Some(*index)); }
            let input = capture_media_input(value, &localized)?.expect("validated media string");
            let index = inputs.len();
            indices.insert(input.uri.clone(), index);
            inputs.push(input);
            Ok(Some(index))
        })?;
        Ok(Self { tree, inputs })
    }
}
pub(super) fn rebuild(py: Python<'_>, tree: Tree, result: &LocalizedMedia, store: Py<PyAny>) -> PyResult<Py<PyAny>> {
    let conversion = (|| {
        let media = py.import("omni_flow.data_flow.client.media")?;
        let uri_type = media.getattr("LocalizedMediaUri")?;
        let mut scopes = HashMap::new();
        for handle in &result.handles {
            scopes.insert(Arc::as_ptr(handle) as usize, Py::new(py, NativeBlobScope { inner: handle.clone() })?);
        }
        let mut values = Vec::with_capacity(result.values.len());
        for (uri, handle) in &result.values {
            values.push(uri_type.call1((uri, &scopes[&(Arc::as_ptr(handle) as usize)]))?.unbind());
        }
        let value = tree.rebuild(py, &values)?;
        let handles = result.handles.iter().map(|h| scopes[&(Arc::as_ptr(h) as usize)].clone_ref(py)).collect::<Vec<_>>();
        let lease = media.getattr("MediaLease")?.call1((store, handles))?;
        Ok(PyTuple::new(py, [value, lease.unbind()])?.unbind().into_any())
    })();

    conversion
}

fn encoded_media(source: &str) -> bool {
    let Some((header,_))=source.strip_prefix("data:").and_then(|v|v.split_once(',')) else {return false;};
    let header=header.to_ascii_lowercase();
    header.ends_with(";base64") && matches!(header.split('/').next(),Some("image"|"audio"|"video"))
}
pub(super) struct StageTree {
    pub tree: Tree,
    pub inputs: Vec<(String,String)>,
    pub descriptors: Vec<Py<PyAny>>,
}
impl StageTree {
    pub(super) fn capture(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut inputs = Vec::new();
        let mut descriptors = Vec::new();
        let mapping = py.import("collections.abc")?.getattr("Mapping")?;
        let dict = py.import("builtins")?.getattr("dict")?;
        let tree = TreeCodec::new(py)?.capture(value, &mut |value| {
            if let Ok(text) = value.downcast::<PyString>() {
                let text = text.to_str()?;
                if text.starts_with("omniflow-media://") || encoded_media(text) {
                    return Err(PyValueError::new_err("media publication requires a descriptor with url and id, not a raw media URI"));
                }
                return Ok(None);
            }
            if !value.is_instance(&mapping)? {return Ok(None);}
            let source = value.call_method1("get", ("url",))?;
            let Ok(text) = source.downcast::<PyString>() else {return Ok(None);};
            let source = text.to_str()?;
            if !encoded_media(source) {return Ok(None);}
            let media_id = value.call_method1("get", ("id",))?.extract::<String>()
                .map_err(|_|PyValueError::new_err("media descriptor requires an explicit nonempty business id"))?;
            if media_id.is_empty() || media_id.len()>1024 || media_id.chars().any(char::is_control) {
                return Err(PyValueError::new_err("media requires a nonempty business id (at most 1024 bytes)"));
            }
            let index = inputs.len();
            inputs.push((source.to_owned(),media_id));
            descriptors.push(dict.call1((value,))?.unbind());
            Ok(Some(index))
        })?.lists();
        Ok(Self { tree, inputs, descriptors })
    }
}
pub(super) async fn stage(scope: Arc<BlobHandle>, inputs: Vec<(String,String)>) -> omni_flow_data_flow_v2::types::Result<Vec<(String, bool)>> {
    scope.stage_data_uris_async(inputs).await
}

pub(super) fn rebuild_staged(py: Python<'_>, tree: Tree, values: Vec<(String, bool)>, scope: Py<NativeBlobScope>, descriptors: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    let uri_type = py.import("omni_flow.data_flow.client.media")?.getattr("LocalizedMediaUri")?;
    let values = values.into_iter().zip(descriptors).map(|((value, media), descriptor)| {
        let url = if media { uri_type.call1((value, &scope))?.unbind() }
                  else { value.into_pyobject(py)?.unbind().into_any() };
        descriptor.bind(py).set_item("url", url)?;
        Ok(descriptor)
    }).collect::<PyResult<Vec<_>>>()?;
    tree.rebuild(py, &values)
}
