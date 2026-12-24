//! SDK startup receipt and rollback. Request lifecycle remains in the engine;
//! this owner pins the original payload lease until delivery or physical drain.
use super::*;
use crate::python_payload::PythonPayloadLease;
use omni_native_runtime::{io::AsyncMutex, bindings::future::{NativeCompletionPort, bound_owned_future_to_python}};
use std::pin::Pin;

type StartFuture = Pin<Box<dyn Future<Output=Result<GraphCallHandle>> + Send>>;
struct State { pending: Option<StartFuture>, result: Option<Result<GraphCallHandle>> }
struct Owner {
    state: AsyncMutex<State>,
    lease: Mutex<Option<Py<PythonPayloadLease>>>,
    context: Arc<Mutex<Option<Arc<crate::execution::GraphCallContext>>>>,
    accepted: AtomicBool,
}
impl Owner {
    fn payload_lease(&self,py:Python<'_>)->PyResult<Py<PythonPayloadLease>> {
        self.lease.lock().unwrap().as_ref().map(|lease|lease.clone_ref(py))
            .ok_or_else(||PyRuntimeError::new_err("SDK startup lease was abandoned"))
    }
    fn abort_lease(&self) {
        let lease=self.lease.lock().unwrap().take();
        if let Some(lease)=lease {
            omni_native_runtime::bindings::python::with_python(|py|lease.borrow(py).abort());
        }
    }
    fn abandon_unstarted(&self)->bool {
        let pending={
            let Ok(mut state)=self.state.try_lock() else {return false;};
            let pending=state.pending.take();
            if pending.is_some() {state.result=Some(Err(Error::Runtime("SDK startup abandoned before acceptance".into())));}
            pending
        };
        if let Some(pending)=pending {
            self.abort_lease();
            drop(pending);
            self.accepted.store(true,Ordering::Release);
            true
        } else {false}
    }
    async fn started(&self)->Result<GraphCallHandle> {
        let mut state=self.state.lock().await;
        if let Some(pending)=state.pending.take() {
            let result=pending.await;
            if let Ok(handle)=&result {
                omni_native_runtime::bindings::python::with_python(|py|self.payload_lease(py).map(|lease|lease.borrow(py).bind_handle(handle))).map_err(callback_error)?;
            }
            state.result=Some(result);
        }
        state.result.as_ref().ok_or_else(||Error::Runtime("SDK startup receipt missing".into()))?.clone()
    }
    async fn abort(&self)->Result<()> {
        // Join the original initialization or rollback, including failures
        // which never delivered a public handle.
        // Acquiring this mutex joins a startup already being driven. If no
        // caller accepted the pending body, discard it without starting work.
        let abandoned={
            let mut state=self.state.lock().await;
            let pending=state.pending.take();
            if pending.is_some() {
                state.result=Some(Err(Error::Runtime("SDK startup abandoned before acceptance".into())));
            }
            pending
        };
        if let Some(pending)=abandoned {
            drop(pending);
            self.abort_lease();
            return Ok(());
        }
        let context=self.context.lock().unwrap().clone();
        if let Some(context)=context {
            if !context.initialization_failed() {
                context.cancel("graph initialization observer stopped");
            }
            context.close_result_consumer();
            context.wait_drained().await.ok_or_else(||Error::Runtime("SDK startup rollback owner stopped".into()))??;
        }
        self.abort_lease();
        Ok(())
    }
}
#[pyclass(name="SdkGraphStartOwner",module="omni_flow.control_flow._native")]
pub(super) struct PythonStartOwner { inner:Arc<Owner> }
impl PythonStartOwner {
    pub(super) fn new(pending:StartFuture,lease:Py<PythonPayloadLease>,
        context:Arc<Mutex<Option<Arc<crate::execution::GraphCallContext>>>>)->Self {
        Self {inner:Arc::new(Owner {state:AsyncMutex::new(State {pending:Some(pending),result:None}),
            lease:Mutex::new(Some(lease)),context,accepted:AtomicBool::new(false)})}
    }
}
impl Drop for PythonStartOwner {
    fn drop(&mut self) {
        if !self.inner.accepted.load(Ordering::Acquire) {
            if self.inner.abandon_unstarted() {return;}
            let owner=self.inner.clone();
            crate::support::task::Task::spawn_background(async move {let _=owner.abort().await;});
        }
    }
}
#[pymethods]
impl PythonStartOwner {
    fn abandon_unstarted(&self)->bool {self.inner.abandon_unstarted()}
    fn payload_lease(&self,py:Python<'_>)->PyResult<Py<PythonPayloadLease>> {self.inner.payload_lease(py)}
    fn wait_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {
            let handle=owner.started().await?;
            if !handle.wait_started().await {return Err(Error::Runtime("graph call was cancelled before start".into()));}
            Ok(handle)
        },|handle,py|Ok(Py::new(py,PythonGraphCallHandle {handle,result_binding:None})?.into_any()),error,||Ok(()))
    }
    fn abort_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {owner.abort().await?;owner.accepted.store(true,Ordering::Release);Ok(())},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn accept(&self) {self.inner.accepted.store(true,Ordering::Release);}
}
pub(super) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<PythonStartOwner>()}
