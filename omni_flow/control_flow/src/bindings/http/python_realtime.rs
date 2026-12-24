//! Thin opaque boundaries for shared realtime owners.
use crate::roles::realtime::PrefillGate;
use pyo3::{prelude::*,exceptions::PyValueError};
use std::sync::Mutex;
#[pyclass(name="RealtimePrefillGate",module="omni_flow.control_flow._native")]
struct PythonPrefillGate {inner:Mutex<PrefillGate>}
#[pymethods]
impl PythonPrefillGate {
    #[new]
    fn new(policy:&Bound<'_,PyAny>)->PyResult<Self> {
        let policy=crate::python_protocol::from_python(policy)?;
        Ok(Self {inner:Mutex::new(PrefillGate::new(policy).map_err(|error|PyValueError::new_err(error.to_string()))?)})
    }
    fn begin_turn(&self,now_ms:i64) {self.inner.lock().unwrap().begin(now_ms);}
    fn end_turn(&self) {self.inner.lock().unwrap().end();}
    #[pyo3(signature=(*,now_ms,audio_ms,video_frames))]
    fn should_schedule(&self,now_ms:i64,audio_ms:i64,video_frames:i64)->bool {self.inner.lock().unwrap().should_schedule(now_ms,audio_ms,video_frames)}
    #[pyo3(signature=(*,now_ms,audio_ms,video_frames))]
    fn mark_scheduled(&self,now_ms:i64,audio_ms:i64,video_frames:i64) {self.inner.lock().unwrap().mark(now_ms,audio_ms,video_frames);}
}
#[pyfunction]
fn validate_realtime_prefill_policy(policy:&Bound<'_,PyAny>)->PyResult<()> {
    let policy:crate::roles::realtime::PrefillPolicy=crate::python_protocol::from_python(policy)?;
    policy.validate().map_err(|error|PyValueError::new_err(error.to_string()))
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<PythonPrefillGate>()?;
    module.add_class::<PythonRealtimeWork>()?;
    module.add_class::<PythonOrderedQueue>()?;
    module.add_class::<PythonJsonWriter>()?;
    module.add_class::<PythonSessionRegistry>()?;
    module.add_class::<PythonSessionAttachment>()?;
    module.add_function(wrap_pyfunction!(resolve_realtime_session_id,module)?)?;
    module.add_function(wrap_pyfunction!(validate_realtime_prefill_policy,module)?)
}


#[pyclass(name="RealtimeSessionRegistry",module="omni_flow.control_flow._native")]
struct PythonSessionRegistry {inner:crate::roles::realtime::SessionRegistry}
#[pyclass(name="RealtimeSessionAttachment",module="omni_flow.control_flow._native")]
struct PythonSessionAttachment {inner:crate::roles::realtime::SessionAttachment}
#[pymethods]
impl PythonSessionAttachment {
    #[getter] fn session_id(&self)->String {self.inner.session_id.clone()}
    #[getter] fn attachment_id(&self)->String {self.inner.attachment_id.clone()}
    fn release(&self)->bool {self.inner.release()}
}
fn invalid(error:crate::Error)->PyErr {PyValueError::new_err(error.to_string())}
#[pyfunction]
fn resolve_realtime_session_id(value:&str)->PyResult<String> {crate::roles::realtime::session_id(value).map_err(invalid)}
#[pymethods]
impl PythonSessionRegistry {
    #[new] fn new()->Self {Self {inner:Default::default()}}
    fn attach(&self,session_id:&str,attachment_id:&str)->PyResult<bool> {self.inner.attach(session_id,attachment_id).map_err(invalid)}
    fn detach(&self,session_id:&str,attachment_id:&str)->bool {self.inner.detach(session_id,attachment_id)}
    #[pyo3(signature=(session_id,attachment_id=None))]
    fn claim(&self,session_id:&str,attachment_id:Option<String>)->PyResult<Option<PythonSessionAttachment>> {
        let session=crate::roles::realtime::session_id(session_id).map_err(invalid)?;
        let id=attachment_id.filter(|value|!value.is_empty()).map(Ok).unwrap_or_else(crate::roles::http_request::identifier).map_err(|e|invalid(e.into()))?;
        Ok(self.inner.claim(session,id).map_err(invalid)?.map(|inner|PythonSessionAttachment {inner}))
    }
    #[pyo3(signature=(event_loop,port,session_id,attachment_id=None,timeout_s=3.,poll_interval_s=0.025))]
    fn claim_after_detach_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        session_id:&str,attachment_id:Option<String>,timeout_s:f64,poll_interval_s:f64)->PyResult<Py<PyAny>> {
        if timeout_s<0. {return Err(PyValueError::new_err("realtime reattach timeout cannot be negative"));}
        if !poll_interval_s.is_finite() || poll_interval_s<=0. {return Err(PyValueError::new_err("realtime reattach poll interval must be positive"));}
        let timeout=crate::support::deadline::duration_from_seconds(timeout_s).map_err(invalid)?;
        let session=crate::roles::realtime::session_id(session_id).map_err(invalid)?;
        let id=attachment_id.filter(|value|!value.is_empty()).map(Ok).unwrap_or_else(crate::roles::http_request::identifier).map_err(|e|invalid(e.into()))?;
        let owner=self.inner.clone();let token=crate::execution::invocation::CancellationToken::default();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            async move {owner.claim_after_detach(session,id,timeout,token).await},
            |value,py|match value {Some(inner)=>Ok(Py::new(py,PythonSessionAttachment {inner})?.into_any()),None=>Ok(py.None())},
            crate::python_graph_call::error,||Ok(()))
    }
}

use crate::roles::realtime_queue::{OrderedQueue,Work,Runner};
use crate::roles::graph_call::OriginFuture;
use crate::execution::invocation::CancellationToken;
use omni_native_runtime::bindings::dispatch::{DispatchSender,NativeDispatchPort};
use omni_native_runtime::bindings::future::NativeCompletionPort;
use std::sync::Arc;
type Payload=Arc<Py<PyAny>>;
#[pyclass(name="RealtimeWork",module="omni_flow.control_flow._native")]
struct PythonRealtimeWork {work:Work<Payload>}
#[pymethods]
impl PythonRealtimeWork {
    #[getter] fn sequence_no(&self)->u64 {self.work.sequence_no}
    #[getter] fn epoch(&self)->u64 {self.work.epoch}
    #[getter] fn payload(&self,py:Python<'_>)->Py<PyAny> {self.work.payload.clone_ref(py)}
}
struct PythonRunner {
    callback:Mutex<Payload>,error:Option<Payload>,context:Payload,dispatcher:DispatchSender,
}
impl PythonRunner {
    fn invoke(&self,work:Work<Payload>,error:Option<crate::Error>,token:CancellationToken)->OriginFuture<()> {
        let callback=if error.is_some() {self.error.clone()}else{Some(self.callback.lock().unwrap().clone())};
        let dispatcher=self.dispatcher.clone();let context=self.context.clone();
        Box::pin(async move {
            let Some(callback)=callback else {return Err(error.unwrap_or_else(||crate::Error::Runtime("realtime callback missing".into())));};
            let call=dispatcher.call_async(move |py| {
                let work=Py::new(py,PythonRealtimeWork {work})?;
                let args=if let Some(error)=error {
                    let exception=crate::python_graph_call::error(error);
                    pyo3::types::PyTuple::new(py,[work.into_any(),exception.value(py).clone().unbind().into_any()])?
                }else{pyo3::types::PyTuple::new(py,[work.into_any()])?};
                py.import("omni_flow.utils.native_runtime.calls")?.getattr("invoke_on_loop_in_context")?
                    .call1((context.as_ref(),callback.as_ref(),args)).map(Bound::unbind)
            },|py,value|value.map(|_|()).map_err(|error| {
                if py.import("asyncio").and_then(|module|module.getattr("CancelledError"))
                    .is_ok_and(|class|error.value(py).is_instance(&class).unwrap_or(false)) {crate::Error::Settled}
                else {crate::python_public_transport::transport_callback_error(error)}
            })).map_err(crate::Error::Runtime)?;
            let cancellation=call.cancellation.clone();let _subscription=token.subscribe(Arc::new(move ||cancellation.cancel()));
            call.result.await.ok_or_else(||crate::Error::Runtime("realtime business callback stopped".into()))?
        })
    }
}
impl Runner<Payload> for PythonRunner {
    fn run(&self,work:Work<Payload>,cancel:CancellationToken)->OriginFuture<()> {self.invoke(work,None,cancel)}
    fn failed(&self,work:Work<Payload>,error:crate::Error,cancel:CancellationToken)->OriginFuture<()> {self.invoke(work,Some(error),cancel)}
}
#[pyclass(name="OrderedRealtimeQueue",module="omni_flow.control_flow._native")]
struct PythonOrderedQueue {inner:Arc<OrderedQueue<Payload>>,runner:Arc<PythonRunner>}
#[pymethods]
impl PythonOrderedQueue {
    #[new]
    #[pyo3(signature=(runner,dispatcher,max_pending=8,on_error=None))]
    fn new(py:Python<'_>,runner:Py<PyAny>,dispatcher:&NativeDispatchPort,max_pending:usize,on_error:Option<Py<PyAny>>)->PyResult<Self> {
        let runner=Arc::new(PythonRunner {callback:Mutex::new(Arc::new(runner)),error:on_error.map(Arc::new),
            context:Arc::new(py.import("contextvars")?.call_method0("copy_context")?.unbind()),dispatcher:dispatcher.sender()?});
        Ok(Self {inner:OrderedQueue::new(max_pending,runner.clone()).map_err(invalid)?,runner})
    }
    #[getter] fn phase(&self)->String {self.inner.snapshot().0.name().into()}
    #[getter] fn epoch(&self)->u64 {self.inner.snapshot().1}
    #[getter] fn pending(&self)->usize {self.inner.snapshot().2}
    #[getter] fn active(&self)->Option<PythonRealtimeWork> {self.inner.snapshot().3.map(|work|PythonRealtimeWork {work})}
    fn set_runner(&self,runner:Py<PyAny>) {
        let previous=std::mem::replace(&mut *self.runner.callback.lock().unwrap(),Arc::new(runner));drop(previous);
    }
    fn start(&self)->PyResult<()> {self.inner.start().map_err(crate::python_graph_call::error)}
    fn submit_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,payload:Py<PyAny>)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            async move {owner.submit(Arc::new(payload)).await},
            |work,py|Ok(Py::new(py,PythonRealtimeWork {work})?.into_any()),crate::python_graph_call::error,||Ok(()))
    }
    fn drain_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            async move {owner.drain().await},|(),py|Ok(py.None()),crate::python_graph_call::error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,reset_sequence=false,cancel_active=true))]
    fn reset_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,reset_sequence:bool,cancel_active:bool)->PyResult<Py<PyAny>> {
        if cancel_active {self.runner.dispatcher.ensure_external_close(py)?;self.runner.dispatcher.ensure_confirmed_close(py)?;}
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.reset(reset_sequence,cancel_active).await},|value,py|Ok(value.into_pyobject(py)?.unbind().into_any()),crate::python_graph_call::error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,reset_sequence=false,cancel_active=true))]
    fn reset_owned_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,reset_sequence:bool,cancel_active:bool)->PyResult<Py<PyAny>> {
        if cancel_active {self.runner.dispatcher.ensure_external_close(py)?;self.runner.dispatcher.ensure_confirmed_close(py)?;}
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_cancellable_owned_future_to_python(py,event_loop,port,
            async move {owner.reset(reset_sequence,cancel_active).await},
            |value,py|Ok(value.into_pyobject(py)?.unbind().into_any()),crate::python_graph_call::error,||Ok(()),Arc::new(||{}))
    }
    #[pyo3(signature=(event_loop,port,dispatcher,owner_loop,graceful=false))]
    fn close_with_dispatcher_owned_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
        dispatcher:Py<NativeDispatchPort>,owner_loop:Py<PyAny>,graceful:bool)->PyResult<Py<PyAny>> {
        self.runner.dispatcher.ensure_external_close(py)?;
        self.runner.dispatcher.ensure_confirmed_close(py)?;
        if !dispatcher.borrow(py).owns_sender(&self.runner.dispatcher)? {
            return Err(PyValueError::new_err("realtime close dispatcher belongs to another queue binding"));
        }
        if owner_loop.call_method0(py,"is_closed")?.is_truthy(py)? {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("close realtime business before closing its callback loop"));
        }
        let tail=NativeDispatchPort::close_action(py,dispatcher,owner_loop)?;
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_cancellable_owned_future_to_python(py,event_loop,port,
            async move {
                let mut errors=Vec::new();
                if graceful {if let Err(error)=owner.drain().await {errors.push(QueueCloseError::Queue(error));}}
                if let Err(error)=owner.close().await {errors.push(QueueCloseError::Queue(error));}
                // The original queue has returned its physical callback fence.
                // Always join its original port and remove the FD through the
                // existing close action, preserving both failure receipts.
                if let Err(error)=tail().await {errors.push(QueueCloseError::Dispatcher(error));}
                if errors.is_empty(){Ok(())}else{Err(errors)}
            },|(),py|Ok(py.None()),queue_close_error,||Ok(()),Arc::new(||{}))
    }
    #[pyo3(signature=(event_loop,port,graceful=false))]
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,graceful:bool)->PyResult<Py<PyAny>> {
        self.runner.dispatcher.ensure_external_close(py)?;
        self.runner.dispatcher.ensure_confirmed_close(py)?;
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {let drained=if graceful {owner.drain().await}else{Ok(())};let closed=owner.close().await;drained.and(closed)},
            |(),py|Ok(py.None()),crate::python_graph_call::error,||Ok(()))
    }
}
enum QueueCloseError {Queue(crate::Error),Dispatcher(String)}
fn queue_close_error(errors:Vec<QueueCloseError>)->PyErr {
    omni_native_runtime::bindings::python::with_python(|py| {
        let mut errors=errors.into_iter().map(|error|match error {
            QueueCloseError::Queue(error)=>crate::python_graph_call::error(error),
            QueueCloseError::Dispatcher(error)=>pyo3::exceptions::PyRuntimeError::new_err(error),
        });
        let initial=errors.next().expect("failed close has an error");
        let mut cleanup=Vec::new();
        for error in errors {
            if error.value(py).as_ptr()!=initial.value(py).as_ptr() &&
                !cleanup.iter().any(|previous:&PyErr|previous.value(py).as_ptr()==error.value(py).as_ptr()) {
                cleanup.push(error);
            }
        }
        if !cleanup.is_empty() {
            if let Some(cause)=initial.cause(py) {cleanup.push(cause);}
            let cause=if cleanup.len()==1 {cleanup.pop().unwrap()} else {
                let failures=pyo3::types::PyList::new(py,cleanup.iter().map(|error|error.value(py)))
                    .and_then(|failures|py.import("builtins")?.getattr("BaseExceptionGroup")?
                        .call1(("realtime queue shutdown cleanup failures",failures)));
                match failures {Ok(group)=>PyErr::from_value(group),Err(error)=>error}
            };
            initial.set_cause(py,Some(cause));
        }
        initial
    })
}
impl Drop for PythonOrderedQueue {
    fn drop(&mut self) {let owner=self.inner.clone();crate::support::task::Task::spawn(async move {let _=owner.close().await;});}
}


struct NativeJsonSender {socket:Arc<crate::transport::http::WebSocket>}
impl Runner<serde_json::Value> for NativeJsonSender {
    fn run(&self,work:Work<serde_json::Value>,cancel:CancellationToken)->OriginFuture<()> {
        let socket=self.socket.clone();
        Box::pin(async move {
            if socket.cancelled.is_cancelled(){return Ok(());}
            let message=serde_json::to_string(&work.payload).map_err(|error|crate::Error::Protocol(error.to_string()))?;
            // Aborting an accepted frame requires shutting down its physical
            // writer, then joining the original write acknowledgement.
            let cancelled=socket.cancelled.clone();
            let _subscription=cancel.subscribe(Arc::new(move ||cancelled.cancel()));
            socket.send(tokio_tungstenite::tungstenite::Message::Text(message.into())).await
                .map_err(|error|crate::Error::RpcConnection(error.to_string()))
        })
    }
}
#[pyclass(name="RealtimeJsonWriter",module="omni_flow.control_flow._native")]
struct PythonJsonWriter {queue:Arc<OrderedQueue<serde_json::Value>>,session:String}
#[pymethods]
impl PythonJsonWriter {
    #[new]
    #[pyo3(signature=(socket,session,max_pending=64))]
    fn new(socket:&crate::python_http::PythonWebSocket,session:String,max_pending:usize)->PyResult<Self> {
        if session.is_empty(){return Err(PyValueError::new_err("realtime writer requires session_id"));}
        let queue=OrderedQueue::new(max_pending,Arc::new(NativeJsonSender {socket:socket.owner.clone()})).map_err(invalid)?;
        queue.start().map_err(invalid)?;Ok(Self {queue,session})
    }
    fn send_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,kind:&str,payload:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let fields:serde_json::Map<String,serde_json::Value>=crate::python_protocol::from_python(payload)?;
        let mut value=serde_json::json!({"type":kind,"session_id":self.session});
        value.as_object_mut().unwrap().extend(fields);
        let queue=self.queue.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,async move {queue.submit(value).await.map(|_|())},
            |(),py|Ok(py.None()),crate::python_graph_call::error,||Ok(()))
    }
    fn drain_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let queue=self.queue.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,async move {queue.drain().await},
            |(),py|Ok(py.None()),crate::python_graph_call::error,||Ok(()))
    }
    fn close_owned_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let queue=self.queue.clone();
        omni_native_runtime::bindings::future::bound_cancellable_owned_future_to_python(py,event_loop,port,async move {
            let drained=queue.drain().await;let closed=queue.close().await;drained.and(closed)
        },|(),py|Ok(py.None()),crate::python_graph_call::error,||Ok(()),Arc::new(||{}))
    }
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let queue=self.queue.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let drained=queue.drain().await;let closed=queue.close().await;drained.and(closed)
        },|(),py|Ok(py.None()),crate::python_graph_call::error,||Ok(()))
    }
}
impl Drop for PythonJsonWriter {fn drop(&mut self){let queue=self.queue.clone();crate::support::task::Task::spawn_background(async move {let _=queue.close().await;});}}

#[cfg(test)]
mod owned_close_error_tests {
    use super::*;
    #[test]
    fn queue_close_keeps_original_business_error_and_all_cleanup_causes() {
        pyo3::prepare_freethreaded_python();
        omni_native_runtime::bindings::python::with_python(|py| {
            let primary=pyo3::exceptions::PyValueError::new_err("actual callback failed");
            let identity=primary.value(py).as_ptr();
            let original_cause=pyo3::exceptions::PyOSError::new_err("original callback cause");
            let cause_identity=original_cause.value(py).as_ptr();
            primary.set_cause(py,Some(original_cause));
            let primary=crate::python_public_transport::transport_callback_error(primary);
            let result=queue_close_error(vec![QueueCloseError::Queue(primary.clone()),QueueCloseError::Queue(primary),
                QueueCloseError::Dispatcher("original reader removal refused".into())]);
            assert_eq!(result.value(py).as_ptr(),identity);
            let causes=result.cause(py).unwrap();
            let children=causes.value(py).getattr("exceptions").unwrap();
            assert!(children.get_item(0).unwrap().str().unwrap().to_string().contains("original reader removal refused"));
            assert_eq!(children.get_item(1).unwrap().as_ptr(),cause_identity);
            assert_eq!(children.len().unwrap(),2);
        });
    }
}
