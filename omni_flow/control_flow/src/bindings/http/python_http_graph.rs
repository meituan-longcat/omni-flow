//! Python facades for the native graph HTTP protocol, without a second state
//! machine. Python is retained only for caller-owned input/output objects.
use crate::roles::http_graph::{GraphHttpState, TerminalPolicy};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{prelude::*, types::{PyBytes, PyDict, PyTuple}, exceptions::PyValueError};
use std::sync::{Arc,Mutex};

#[pyclass(name="GraphHttpTerminalPolicy", frozen, module="omni_flow.control_flow._native")]
pub(crate) struct PythonTerminalPolicy {policy: TerminalPolicy}
#[pymethods]
impl PythonTerminalPolicy {
    #[new]
    fn new(retain_keys: Vec<String>, required_keys: Vec<String>) -> PyResult<Self> {
        let policy=TerminalPolicy {retain_keys,required_keys};
        policy.validate().map_err(|error|PyValueError::new_err(error.to_string()))?;
        Ok(Self {policy})
    }
    #[getter]
    fn retain_keys<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,PyTuple>> {PyTuple::new(py,&self.policy.retain_keys)}
    #[getter]
    fn required_keys<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,PyTuple>> {PyTuple::new(py,&self.policy.required_keys)}
    fn select(&self,py:Python<'_>,value:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        if !value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {return Ok(py.None());}
        for key in &self.policy.required_keys {if !value.contains(key)? {return Ok(py.None());}}
        let output=PyDict::new(py);
        for key in &self.policy.retain_keys {if value.contains(key)? {output.set_item(key,value.get_item(key)?)?;}}
        Ok(output.unbind().into_any())
    }
    fn require_selected(&self,py:Python<'_>,graph_name:&str,selected:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        if selected.is_none() {
            self.policy.require_selected(graph_name,None).map_err(|e|crate::python_graph_call::error(e.into()))?;
        }
        Ok(py.import("builtins")?.getattr("dict")?.call1((selected,))?.unbind())
    }
}
#[pyclass(name="GraphHttpState", module="omni_flow.control_flow._native")]
struct PythonGraphHttpState {state:Mutex<GraphHttpState>}
#[pymethods]
impl PythonGraphHttpState {
    #[new]
    #[pyo3(signature=(graph,policy=None))]
    fn new(graph:String,policy:Option<&PythonTerminalPolicy>)->PyResult<Self> {
        Ok(Self {state:Mutex::new(GraphHttpState::new(graph,policy.map(|value|value.policy.clone()))
            .map_err(|e|crate::python_graph_call::error(e.into()))?)})
    }
    #[getter]
    fn business_finished(&self)->bool {self.state.lock().unwrap().business_finished()}
    #[getter]
    fn terminal(&self)->bool {self.state.lock().unwrap().terminal()}
    #[getter]
    fn full_text(&self)->String {self.state.lock().unwrap().full_text().into()}
    fn wait(&self,py:Python<'_>,payload:&Bound<'_,PyAny>,text:&str)->PyResult<Py<PyAny>> {
        let payload=crate::python_protocol::from_python(payload)?;
        let frame=self.state.lock().unwrap().wait(payload,text);
        crate::python_protocol::to_python(py,&frame)
    }
    fn finish(&self,py:Python<'_>,payload:&Bound<'_,PyAny>,system_finish:bool)->PyResult<Py<PyAny>> {
        let payload=crate::python_protocol::from_python(payload)?;
        let frame=self.state.lock().unwrap().finish(payload,system_finish);
        crate::python_protocol::to_python(py,&frame)
    }
    fn commit_finish(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let frame=self.state.lock().unwrap().commit_finish();
        crate::python_protocol::to_python(py,&frame)
    }
    fn fail(&self,py:Python<'_>,message:String)->PyResult<Py<PyAny>> {
        let frame=self.state.lock().unwrap().fail(message);
        crate::python_protocol::to_python(py,&frame)
    }
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<PythonOutputCodecs>()?;
    module.add_class::<PythonOutputStream>()?;
    module.add_class::<PythonTerminalPolicy>()?;
    module.add_class::<PythonGraphHttpState>()?;
    module.add_class::<PythonChatState>()?;
    module.add_function(wrap_pyfunction!(http_pcm_audio,module)?)?;
    module.add_class::<PythonTranscriptionState>()?;
    module.add_function(wrap_pyfunction!(http_request_defaults,module)?)?;
    module.add_function(wrap_pyfunction!(http_graph_request,module)?)?;
    module.add_function(wrap_pyfunction!(prepare_chat_request,module)?)?;
    module.add_function(wrap_pyfunction!(chat_output_options,module)?)?;
    module.add_function(wrap_pyfunction!(parse_tool_output,module)?)?;
    module.add_function(wrap_pyfunction!(merge_chat_request,module)?)?;
    module.add_function(wrap_pyfunction!(http_session_id,module)?)?;
    Ok(())
}

#[pyclass(name="OpenAIChatState",module="omni_flow.control_flow._native")]
struct PythonChatState {state:Mutex<crate::roles::openai::ChatState>}
#[pymethods]
impl PythonChatState {
    #[new]
    fn new(options:&Bound<'_,PyAny>)->PyResult<Self> {
        Ok(Self {state:Mutex::new(crate::roles::openai::ChatState::new(crate::python_protocol::from_python(options)?).map_err(|e|crate::python_graph_call::error(e.into()))?)})
    }
    fn media_candidates(&self,py:Python<'_>,kind:&str,payload:&Bound<'_,PyAny>)->PyResult<Vec<String>> {
        let payload=crate::python_protocol::from_python(payload)?;
        Ok(py.without_gil(||self.state.lock().unwrap().media_candidates(kind,&payload)))
    }
    fn write<'py>(&self,py:Python<'py>,data:Vec<u8>)->PyResult<Bound<'py,PyBytes>> {
        let bytes=py.without_gil(|| -> crate::Result<Vec<u8>> {
            let mut output=vec![];
            let mut state=self.state.lock().unwrap();
            for line in String::from_utf8_lossy(&data).lines().filter(|line|!line.trim().is_empty()) {
                let Ok(frame)=serde_json::from_str::<serde_json::Value>(line) else {continue;};
                let frame=frame.as_object().ok_or_else(||crate::Error::Protocol("graph frame must be an object".into()))?;
                let kind=frame.get("kind").and_then(serde_json::Value::as_str).unwrap_or("");
                let payload=frame.get("data").cloned().unwrap_or(serde_json::Value::Null);
                let frames=state.frame(kind,payload,vec![])?;
                output.extend(state.encode(frames,false));
            }
            Ok(output)
        }).map_err(|e|crate::python_graph_call::error(e.into()))?;
        Ok(PyBytes::new(py,&bytes))
    }
    fn frame<'py>(&self,py:Python<'py>,kind:&str,payload:&Bound<'_,PyAny>,media:&Bound<'_,PyAny>)->PyResult<Bound<'py,PyBytes>> {
        let payload=crate::python_protocol::from_python(payload)?;
        let media=crate::python_protocol::from_python(media)?;
        let bytes=py.without_gil(|| {let mut state=self.state.lock().unwrap();
            let frames=state.frame(kind,payload,media)?;
            Ok::<_,crate::Error>(state.encode(frames,false))}).map_err(|e|crate::python_graph_call::error(e.into()))?;
        Ok(PyBytes::new(py,&bytes))
    }
    fn finish<'py>(&self,py:Python<'py>)->Option<Bound<'py,PyBytes>> {
        let bytes=py.without_gil(|| {let mut state=self.state.lock().unwrap();if state.finished{return None;}
            let frames=state.finish();Some(state.encode(frames,true))})?;
        Some(PyBytes::new(py,&bytes))
    }
}


#[pyclass(name="OpenAITranscriptionState",module="omni_flow.control_flow._native")]
struct PythonTranscriptionState {state:Mutex<crate::roles::openai::TranscriptionState>}
#[pymethods]
impl PythonTranscriptionState {
    #[new]
    fn new()->Self {Self {state:Mutex::new(Default::default())}}
    fn frame(&self,py:Python<'_>,kind:&str,payload:&Bound<'_,PyAny>)->PyResult<()> {
        let payload=crate::python_protocol::from_python(payload)?;
        py.allow_threads(||self.state.lock().unwrap().frame(kind,&payload));Ok(())
    }
    fn write(&self,py:Python<'_>,data:Vec<u8>) {py.allow_threads(||self.state.lock().unwrap().write(&data));}
    fn finish(&self,py:Python<'_>)->PyResult<Option<Py<PyBytes>>> {
        let bytes=py.allow_threads(||self.state.lock().unwrap().finish().map(|value|serde_json::to_vec(&value)).transpose())
            .map_err(|error|PyValueError::new_err(error.to_string()))?;
        Ok(bytes.map(|bytes|PyBytes::new(py,&bytes).unbind()))
    }
}

#[pyfunction]
fn http_request_defaults(py:Python<'_>,payload:&Bound<'_,PyAny>,models:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
    let payload=crate::python_protocol::from_python(payload)?;
    let models=crate::python_protocol::from_python(models)?;
    let result=py.allow_threads(||crate::roles::http_request::defaults(payload,&models));
    crate::python_protocol::to_python(py,&result)
}
#[pyfunction]
fn http_graph_request(py:Python<'_>,payload:&Bound<'_,PyAny>,models:&Bound<'_,PyAny>,fields:Vec<String>)->PyResult<Py<PyAny>> {
    let payload=crate::python_protocol::from_python(payload)?;
    let models=crate::python_protocol::from_python(models)?;
    let result=py.allow_threads(||crate::roles::http_request::graph_request(&payload,&models,&fields)).map_err(|e|crate::python_graph_call::error(e.into()))?;
    crate::python_protocol::to_python(py,&result)
}
#[pyfunction]
fn http_session_id(py:Python<'_>,payload:&Bound<'_,PyAny>)->PyResult<String> {
    let payload=crate::python_protocol::from_python(payload)?;
    py.allow_threads(||crate::roles::http_request::session_id(&payload)).map_err(|e|crate::python_graph_call::error(e.into()))
}

#[pyfunction]
#[pyo3(signature=(pcm,sample_rate,channels=1))]
fn http_pcm_audio(py:Python<'_>,pcm:Vec<u8>,sample_rate:u32,channels:u16)->PyResult<Py<PyAny>> {
    let part=py.without_gil(||crate::roles::http_audio::pcm_part(&pcm,sample_rate,channels)).map_err(|e|crate::python_graph_call::error(e.into()))?;
    crate::python_protocol::to_python(py,&part)
}

#[pyfunction]
fn prepare_chat_request(py: Python<'_>, payload: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let payload = crate::python_protocol::from_python(payload)?;
    let result = py.allow_threads(|| -> crate::Result<serde_json::Value> {
        let request = crate::roles::chat_request::normalize(&payload)?;
        let messages = crate::roles::chat_request::template_messages(&request)?;
        Ok(serde_json::json!({"request": request, "messages": messages}))
    }).map_err(crate::python_graph_call::error)?;
    crate::python_protocol::to_python(py, &result)
}
#[pyfunction]
fn merge_chat_request(py: Python<'_>, original: &Bound<'_, PyAny>, converted: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let original = crate::python_protocol::from_python(original)?;
    let converted = crate::python_protocol::from_python(converted)?;
    let result = py.allow_threads(|| crate::roles::chat_request::merge(&original, &converted))
        .map_err(|e| crate::python_graph_call::error(e.into()))?;
    crate::python_protocol::to_python(py, &serde_json::Value::Object(result))
}

#[pyfunction]
#[pyo3(signature=(payload,declared,supported=true))]
fn chat_output_options(py:Python<'_>,payload:&Bound<'_,PyAny>,declared:&Bound<'_,PyAny>,supported:bool)->PyResult<Py<PyAny>> {
    let payload=crate::python_protocol::from_python(payload)?;
    let declared=crate::python_protocol::from_python(declared)?;
    let (protocol,names,parallel)=py.allow_threads(|| {
        let payload=crate::roles::chat_request::normalize(&payload)?;
        if !supported && payload.get("tools").and_then(serde_json::Value::as_array).is_some_and(|tools|!tools.is_empty()) {
            return Err(omni_flow_compute_entry::Error::Protocol("this graph output contract does not support tools".into()));
        }
        crate::roles::chat_request::output_protocol(&payload,declared)
    })
        .map_err(|e|crate::python_graph_call::error(e.into()))?;
    crate::python_protocol::to_python(py,&serde_json::json!({"tool_protocol":protocol,"tool_names":names,"parallel_tool_calls":parallel}))
}

#[pyclass(name="NativeOutputCodecs",module="omni_flow.control_flow._native")]
struct PythonOutputCodecs {codecs:Arc<crate::roles::detokenize::Codecs>}
#[pymethods]
impl PythonOutputCodecs {
    #[new]
    fn new(py:Python<'_>,config:&Bound<'_,PyAny>)->PyResult<Self> {
        let config:crate::roles::detokenize::CodecConfigs=crate::python_protocol::from_python(config)?;
        let codecs=py.allow_threads(||crate::roles::detokenize::Codecs::new(config.into_vec()))
            .map_err(|e|crate::python_graph_call::error(e.into()))?;
        Ok(Self {codecs:Arc::new(codecs)})
    }
    #[pyo3(signature=(preserve_special_tokens=false,sampling=None))]
    fn stream(&self,preserve_special_tokens:bool,sampling:Option<&Bound<'_,PyAny>>)->PyResult<PythonOutputStream> {
        let sampling=sampling.map(crate::python_protocol::from_python).transpose()?.unwrap_or_default();
        let mut stream=self.codecs.stream(preserve_special_tokens);
        stream.configure(&sampling,preserve_special_tokens).map_err(|e|crate::python_graph_call::error(e.into()))?;
        Ok(PythonOutputStream {stream:Arc::new(Mutex::new(stream))})
    }
}
#[pyclass(name="NativeOutputStream",module="omni_flow.control_flow._native")]
struct PythonOutputStream {stream:Arc<Mutex<crate::roles::detokenize::OutputStream>>}
#[pymethods]
impl PythonOutputStream {
    fn frame_async(&self,py:Python<'_>,fields:&Bound<'_,PyAny>,terminal:bool,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let mut fields:serde_json::Map<String,serde_json::Value>=crate::python_protocol::from_python(fields)?;
        let stream=self.stream.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                omni_native_runtime::task::submit_cpu(move || -> crate::Result<_> {
                    stream.lock().unwrap().consume(&mut fields,terminal)?;Ok(fields)
                }).map_err(|e|crate::Error::Runtime(e.into()))?.await.ok_or_else(||crate::Error::Runtime("output decode CPU task was lost".into()))?
            },|fields,py|crate::python_protocol::to_python(py,&fields),crate::python_graph_call::error,||Ok(()))
    }
}

#[pyfunction]
fn parse_tool_output(py:Python<'_>,text:String,tools:&Bound<'_,PyAny>,protocol:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
    let tools:Vec<serde_json::Value>=crate::python_protocol::from_python(tools)?;
    let mut protocol:crate::roles::tool_output::ToolProtocol=crate::python_protocol::from_python(protocol)?;
    let calls=py.allow_threads(|| -> crate::Result<_> {
        protocol.bind_tools(&tools)?;
        let names=tools.iter().filter_map(|tool|tool["function"]["name"].as_str().map(str::to_owned)).collect();
        let mut parser=crate::roles::tool_output::ToolStream::new(protocol,names,true,"native".into())?;
        parser.feed(&text,true)?;Ok(parser.calls().to_vec())
    }).map_err(crate::python_graph_call::error)?;
    crate::python_protocol::to_python(py,&calls)
}
