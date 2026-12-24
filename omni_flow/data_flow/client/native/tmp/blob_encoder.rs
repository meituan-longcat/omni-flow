//! Numerical payload adaptation. Traversal is native and only the original
//! source fields are read; no Mapping/dataclass/Python codec callback runs here.
use super::*;
use omni_flow_data_flow_v2::sdk::blob::MediaInput;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
enum Tree {
    Leaf(Py<PyAny>),
    Media(usize),
    Object(Vec<(Py<PyAny>, Tree)>),
    List(Vec<Tree>),
    Tuple(Vec<Tree>),
}
pub(super) struct EncoderPayload {
    tree: Tree,
    inputs: Vec<MediaInput>,
}
const FIELDS: &[&str] = &[
    "url",
    "path",
    "data",
    "bytes",
    "image",
    "image_url",
    "video",
    "video_url",
    "audio",
    "audio_url",
];
impl EncoderPayload {
    pub(super) fn capture(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        fn node(
            py: Python<'_>,
            value: &Bound<'_, PyAny>,
            inputs: &mut Vec<MediaInput>,
            localized: &Bound<'_, PyAny>,
        ) -> PyResult<Tree> {
            let mut accept = |input: MediaInput| {
                let index = inputs.len();
                inputs.push(input);
                Tree::Media(index)
            };
            if let Some(input) = super::media_tree::capture_media_input(value, localized)? {
                return Ok(accept(input));
            }
            if value.get_type().is(&py.get_type::<PyList>()) {
                let values = value.downcast::<PyList>()?.iter()
                    .map(|value| node(py, &value, inputs, localized)).collect::<PyResult<Vec<_>>>()?;
                return Ok(Tree::List(values));
            }
            if value.get_type().is(&py.get_type::<PyTuple>()) {
                let values = value.downcast::<PyTuple>()?.iter()
                    .map(|value| node(py, &value, inputs, localized)).collect::<PyResult<Vec<_>>>()?;
                return Ok(Tree::Tuple(values));
            }
            if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
                return Err(PyValueError::new_err(
                    "media payload requires builtin sequences, not Python sequence overrides",
                ));
            }
            if value.is_instance_of::<PyDict>() && !value.get_type().is(&py.get_type::<PyDict>()) {
                return Err(PyValueError::new_err(
                    "media payload requires a builtin dict, not Python mapping overrides",
                ));
            }
            let Ok(dict) = value.downcast::<PyDict>() else {
                return Ok(Tree::Leaf(value.clone().unbind()));
            };
            let collapse = dict.len() <= 2
                && dict.keys().iter().all(|key| {
                    key.downcast::<PyString>()
                        .is_ok_and(|v| matches!(v.to_str(), Ok("url" | "id")))
                });
            if collapse {
                if let Some(url) = dict.get_item("url")? {
                    if let Some(input) = super::media_tree::capture_media_input(&url, localized)? {
                        return Ok(accept(input));
                    }
                }
            }
            let mut values = Vec::with_capacity(dict.len());
            for (key, value) in dict.iter() {
                let selected = key
                    .downcast::<PyString>()
                    .is_ok_and(|v| v.to_str().is_ok_and(|k| FIELDS.contains(&k)));
                let child = if selected {
                    node(py, &value, inputs, localized)?
                } else {
                    Tree::Leaf(value.unbind())
                };
                values.push((key.unbind(), child));
            }
            Ok(Tree::Object(values))
        }
        let localized = py.import("omni_flow.data_flow.client.media")?.getattr("LocalizedMediaUri")?;
        let mut inputs = Vec::new();
        let tree = node(py, value, &mut inputs, &localized)?;
        Ok(Self { tree, inputs })
    }
    pub(super) async fn read(
        self,
        store: Arc<BlobStore>,
        name: String,
        session: String,
    ) -> omni_flow_data_flow_v2::types::Result<(Self, Vec<Vec<u8>>)> {
        let bytes = store
            .materialize_media_bytes_async(&name, &session, self.inputs.iter().map(|input| MediaInput {uri: input.uri.clone(), holder: input.holder.clone()}).collect())
            .await?;
        Ok((self, bytes))
    }
    pub(super) fn rebuild(self, py: Python<'_>, bytes: Vec<Vec<u8>>) -> PyResult<Py<PyAny>> {
        fn node(tree: Tree, py: Python<'_>, bytes: &[Py<PyAny>]) -> PyResult<Py<PyAny>> {
            match tree {
                Tree::Leaf(value) => Ok(value),
                Tree::Media(index) => bytes
                    .get(index)
                    .map(|v| v.clone_ref(py))
                    .ok_or_else(|| PyValueError::new_err("native media projection index differs")),
                Tree::Object(values) => {
                    let result = PyDict::new(py);
                    for (key, value) in values {
                        result.set_item(key, node(value, py, bytes)?)?;
                    }
                    Ok(result.unbind().into_any())
                }
                Tree::List(values) => {
                    let values = values.into_iter().map(|value| node(value, py, bytes))
                        .collect::<PyResult<Vec<_>>>()?;
                    Ok(PyList::new(py, values)?.unbind().into_any())
                }
                Tree::Tuple(values) => {
                    let values = values.into_iter().map(|value| node(value, py, bytes))
                        .collect::<PyResult<Vec<_>>>()?;
                    Ok(PyTuple::new(py, values)?.unbind().into_any())
                }
            }
        }
        if bytes.len() != self.inputs.len() {
            return Err(PyValueError::new_err(
                "native media projection count differs",
            ));
        }
        let bytes = bytes
            .into_iter()
            .map(|b| PyBytes::new(py, &b).unbind().into_any())
            .collect::<Vec<_>>();
        node(self.tree, py, &bytes)
    }
}
