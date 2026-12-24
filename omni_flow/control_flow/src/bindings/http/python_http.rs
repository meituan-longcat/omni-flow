//! Only explicit Python HTTP business adapters cross this boundary. Native
//! socket tasks never acquire the GIL or invoke Python directly.
use crate::transport::http::{Exchange, Handler, HttpRequest, HttpServer, Routes, WebSocket};

use omni_native_runtime::bindings::{dispatch::NativeDispatchPort, future::{bound_owned_future_to_python, NativeCompletionPort}, python::PythonBoundary as _};
use pyo3::{prelude::*, exceptions::{PyConnectionError, PyRuntimeError}, types::PyBytes};
use std::{io, sync::Arc};
use hyper::body::Bytes;
use tokio_tungstenite::tungstenite::{Message, protocol::{CloseFrame, frame::coding::CloseCode}};
fn error(error:io::Error)->PyErr {PyConnectionError::new_err(error.to_string())}
async fn on_io<T:Send+'static>(future:impl std::future::Future<Output=io::Result<T>>+Send+'static)->io::Result<T> {
    omni_native_runtime::io::submit(future)?.await.ok_or_else(||io::Error::other("HTTP IO runtime stopped"))?
}
#[pyclass(name="NativeHttpExchange", frozen)]
struct PythonExchange {request:HttpRequest, owner:Arc<Exchange>}
#[pymethods]
impl PythonExchange {
    #[getter] fn method(&self)->&str {&self.request.method}
    #[getter] fn uri(&self)->&str {&self.request.uri}
    #[getter] fn remote(&self)->String {self.request.peer.ip().to_string()}
    #[getter] fn headers(&self)->Vec<(String,String)> {self.request.headers.clone()}
    #[getter] fn body<'py>(&self,py:Python<'py>)->Bound<'py,PyBytes> {PyBytes::new(py,&self.request.body)}
    #[getter] fn closed(&self)->bool {self.owner.cancelled.is_cancelled()}
    fn enter_handler(&self) {
        if let Some(trace)=&self.owner.trace {trace.mark("http_python_handler_entered");}
    }
    #[getter] fn has_json(&self)->bool {self.request.json.is_some()}
    fn parsed_json(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        match &self.request.json {
            Some(Ok(value))=>{
                if let Some(trace)=&self.owner.trace {trace.mark("http_python_json_convert_begin");}
                let result=crate::python_payload::to_py(py,value);
                if let Some(trace)=&self.owner.trace {trace.mark("http_python_json_convert_end");}
                result
            },
            Some(Err(error))=>Err(pyo3::exceptions::PyValueError::new_err(error.clone())),
            None=>Err(pyo3::exceptions::PyValueError::new_err("request has no prepared JSON")),
        }
    }
    #[getter] fn tracing(&self)->bool {self.owner.trace.is_some()}
    fn bind_trace(&self,request:&crate::python_roles::PythonRequestKey,recorder:&crate::python_observability::NativeTimelineRecorder,role:String) {
        if let Some(trace)=&self.owner.trace {
            trace.mark("http_graph_call_entered");
            trace.bind(recorder.recorder.clone(),crate::observability::SpanKey::for_request(
                &request.request,role,"http.ingress","http",""));
        }
    }
    fn json(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let bytes=self.request.body.clone();let trace=self.owner.trace.clone();
        // Parsing owns the native byte buffer and runs on the shared native
        // task executor. Only the final business object conversion takes GIL.
        bound_owned_future_to_python(py,event_loop,port,async move {
            let value=serde_json::from_slice::<serde_json::Value>(&bytes);
            if let Some(trace)=trace {trace.mark("http_json_parsed");}
            value
        },|value,py|crate::python_payload::to_py(py,&value),
            |error|pyo3::exceptions::PyValueError::new_err(error.to_string()),||Ok(()))
    }
    fn start(&self,status:u16,headers:Vec<(String,String)>)->PyResult<()> {self.owner.start(status,headers).map_err(error)}
    fn close(&self) {self.owner.cancelled.cancel();}
    fn try_write(&self,data:&[u8],eof:bool)->PyResult<bool> {self.owner.try_write(data,eof).map_err(error)}
    fn write(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,data:Vec<u8>,eof:bool)->PyResult<Py<PyAny>> {
        let owner=self.owner.clone();
        bound_owned_future_to_python(py,event_loop,port,on_io(async move {
            owner.write(Bytes::from(data)).await?;if eof {owner.finish().await?;}Ok(())
        }),|(),py|Ok(py.None()),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,max_size,heartbeat=None))]
    fn websocket(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,max_size:usize,heartbeat:Option<f64>)->PyResult<Py<PyAny>> {
        let owner=self.owner.clone();
        bound_owned_future_to_python(py,event_loop,port,on_io(async move {owner.websocket(max_size,heartbeat).await}),
            |owner,py|Ok(Py::new(py,PythonWebSocket {owner})?.into_any()),error,||Ok(()))
    }
}
#[pyclass(name="NativeWebSocket", frozen)]
pub(crate) struct PythonWebSocket {pub(crate) owner:Arc<WebSocket>}
#[pymethods]
impl PythonWebSocket {
    #[getter] fn closed(&self)->bool {self.owner.cancelled.is_cancelled()}
    fn send(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,kind:u8,data:Vec<u8>,code:u16)->PyResult<Py<PyAny>> {
        let message=match kind {
            1=>Message::Text(String::from_utf8(data).map_err(|e|PyRuntimeError::new_err(e.to_string()))?.into()),
            2=>Message::Binary(data.into()),
            8=>Message::Close(Some(CloseFrame {code:CloseCode::from(code),reason:String::from_utf8_lossy(&data).into_owned().into()})),
            9=>Message::Ping(data.into()),10=>Message::Pong(data.into()),_=>return Err(PyRuntimeError::new_err("invalid websocket message kind")),
        };
        let owner=self.owner.clone();
        bound_owned_future_to_python(py,event_loop,port,on_io(async move {owner.send(message).await}),|(),py|Ok(py.None()),error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn receive(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        let duration=match timeout {
            Some(value) if value.is_nan()=>return Err(pyo3::exceptions::PyValueError::new_err("receive timeout must not be NaN")),
            Some(value) if value<=0.=>return Err(pyo3::exceptions::PyTimeoutError::new_err("websocket receive timed out")),
            Some(value) if value.is_finite()=>Some(std::time::Duration::try_from_secs_f64(value)
                .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?),
            _=>None,
        };
        let owner=self.owner.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,async move {
            omni_native_runtime::io::observe(async move {owner.receive().await},duration).await?
                .ok_or_else(||io::Error::new(io::ErrorKind::TimedOut,"websocket receive timed out"))
        },|message,py| {
            let (kind,data,code)=match message {
                Some(Message::Text(value))=>(1,value.as_bytes().to_vec(),0),
                Some(Message::Binary(value))=>(2,value.to_vec(),0),
                Some(Message::Close(value))=>(8,vec![],value.map(|v|u16::from(v.code)).unwrap_or(1000)),
                _=>(257,vec![],1006),
            };
            Ok((kind,PyBytes::new(py,&data),code).into_pyobject(py)?.unbind().into_any())
        },|failure|if failure.kind()==io::ErrorKind::TimedOut {
            pyo3::exceptions::PyTimeoutError::new_err(failure.to_string())
        } else {error(failure)},||Ok(()))
    }
}
#[pyclass(name="NativeHttpReadinessGate", frozen)]
struct PythonReadinessGate { gate: Arc<crate::transport::http::ReadinessGate> }
#[pymethods]
impl PythonReadinessGate {
    #[new]
    fn new(header: String, token: String) -> PyResult<Self> {
        if header.is_empty() || token.is_empty() || !header.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-') {
            return Err(pyo3::exceptions::PyValueError::new_err("readiness requires a valid header and nonempty token"));
        }
        Ok(Self { gate: Arc::new(crate::transport::http::ReadinessGate::new(header, token)) })
    }
    #[getter] fn ready(&self) -> bool { self.gate.ready() }
    #[setter] fn set_ready(&self, ready: bool) { self.gate.set_ready(ready); }
}

#[pyclass(name="NativeHttpServer", frozen)]
struct PythonHttpServer {owner:Arc<HttpServer>,sender:omni_native_runtime::bindings::dispatch::DispatchSender}
#[pymethods]
impl PythonHttpServer {
    #[new]
    #[pyo3(signature=(host,port,routes,dispatcher,max_body,readiness=None))]
    fn new(py:Python<'_>,host:String,port:u16,routes:Vec<(String,String,Py<PyAny>)>,dispatcher:&NativeDispatchPort,max_body:usize,readiness:Option<PyRef<'_,PythonReadinessGate>>)->PyResult<Self> {
        let sender=dispatcher.sender()?;let mut native_routes=Routes::new();
        for (method,path,callback) in routes {
            if let Ok(binding)=callback.extract::<PyRef<'_,crate::python_extensions::PythonImplementation>>(py) {
                let crate::extensions::Implementation::Http(handler)=&binding.implementation else {
                    return Err(pyo3::exceptions::PyTypeError::new_err("HTTP route requires a Rust http implementation"));
                };
                if native_routes.insert((method,path),handler.handler()).is_some(){return Err(PyRuntimeError::new_err("duplicate HTTP route"));}
                continue;
            }
            if let Ok(route)=callback.extract::<PyRef<'_,crate::python_native_http_route::PythonNativeGraphHttpRoute>>(py) {
                if native_routes.insert((method,path),route.handler(sender.clone())).is_some(){return Err(PyRuntimeError::new_err("duplicate HTTP route"));}
                continue;
            }
            let callback=Arc::new(callback);let sender=sender.clone();
            let handler:Handler=Arc::new(move |request,exchange| {
                let callback=callback.clone();let sender=sender.clone();
                Box::pin(async move {
                    let owner=exchange.clone();
                    let call=sender.call_async(move |py|{
                        if let Some(trace)=&owner.trace {trace.mark("http_python_adapter_created");}
                        callback.call1(py,(PythonExchange {request,owner},))
                    },
                        |_,result|result.map(|_|()).map_err(|e|io::Error::other(e.to_string()))).map_err(io::Error::other)?;
                    let mut result=call.result;
                    tokio::select! {biased;
                        done=&mut result=>done.ok_or_else(||io::Error::other("HTTP adapter stopped"))?,
                        _=exchange.cancelled.cancelled()=>{
                            call.cancellation.cancel();
                            // Do not abandon Python finally blocks: graph cleanup
                            // and release fences must physically finish on stop.
                            result.await.ok_or_else(||io::Error::other("HTTP adapter stopped"))?
                        }
                    }
                })
            });
            if native_routes.insert((method,path),handler).is_some() {return Err(PyRuntimeError::new_err("duplicate HTTP route"));}
        }
        if let Some(gate) = readiness {
            native_routes = native_routes
                .into_iter()
                .map(|(key, handler)| {
                    if key.0 == "GET" && key.1 == "/livez" {
                        (key, handler)
                    } else {
                        (key, gate.gate.wrap(handler))
                    }
                })
                .collect();
        }
        let owner=py.without_gil(||HttpServer::start(&host,port,native_routes,max_body)).map_err(error)?;
        Ok(Self {owner:Arc::new(owner),sender})
    }
    #[getter] fn port(&self)->u16 {self.owner.address.port()}
    fn stop(&self) {self.owner.stop();}
    fn close_owned_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,dispatcher:Py<NativeDispatchPort>,owner_loop:Py<PyAny>)->PyResult<Py<PyAny>> {
        if !dispatcher.borrow(py).owns_sender(&self.sender)? {
            return Err(PyRuntimeError::new_err("HTTP close dispatcher differs from its original request owner"));
        }
        self.sender.ensure_external_close(py)?;
        self.sender.ensure_confirmed_close(py)?;
        let close=NativeDispatchPort::close_action(py,dispatcher,owner_loop)?;
        let owner=self.owner.clone();
        omni_native_runtime::bindings::future::bound_cancellable_owned_future_to_python(py,event_loop,port,async move {
            owner.stop();
            owner.drained().await?;
            close().await
        },|(),py|Ok(py.None()),PyRuntimeError::new_err,||Ok(()),Arc::new(||{}))
    }
    fn drain(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.owner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {owner.drained().await.map_err(io::Error::other)},|(),py|Ok(py.None()),error,||Ok(()))
    }
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<PythonReadinessGate>()?;
    module.add_class::<PythonHttpServer>()?;module.add_class::<PythonExchange>()?;module.add_class::<PythonWebSocket>()
}
