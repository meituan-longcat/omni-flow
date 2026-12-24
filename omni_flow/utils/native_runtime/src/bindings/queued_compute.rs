//! Original ownership for queued synchronous computation. Cancelling an observer
//! is not completion: queued payload disposal and cleanup precede notification.
use super::{business::BusinessSession, future::{bound_owned_future_to_python, NativeCompletionPort}, python::PythonBoundary as _};
use crate::promise::{promise, Promise, Resolver};
use pyo3::{prelude::*, exceptions::{PyRuntimeError, PyTimeoutError}};
use std::sync::{Arc, Mutex, Condvar};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq)]
enum Phase { Queued, Running, Releasing, Done }
enum Cleanup {
    Python(Py<PyAny>),
    Native(Box<dyn for<'py> FnOnce(Python<'py>)->PyResult<()> + Send>),
}
struct State {
    phase: Phase,
    payload: Option<Py<PyAny>>,
    cleanup: Option<Cleanup>,
    result: Option<PyResult<Py<PyAny>>>,
    waiters: Vec<Resolver<()>>,
    cancelled: bool,
    succeeded: bool,
}
struct Owner { pid:u32, state:Mutex<State>, changed:Condvar, business:BusinessSession }
#[pyclass(name="NativeQueuedCompute", module="omni_flow.utils.native_runtime")]
#[derive(Clone)]
pub struct QueuedCompute { owner:Arc<Owner> }
impl Owner {
    fn check(&self)->PyResult<()> {
        if self.pid != std::process::id() {Err(PyRuntimeError::new_err("queued compute inherited across fork"))} else {Ok(())}
    }
    fn waiter(&self)->Promise<()> {
        let (ready,wait)=promise();
        let mut state=self.state.lock().unwrap();
        if state.phase==Phase::Done {drop(state);ready.resolve(());} else {state.waiters.push(ready);}
        wait
    }
    fn cancel_finish(&self,py:Python<'_>,error:PyErr,cancellation:bool) {
        let (payload,cleanup)={let mut state=self.state.lock().unwrap();(state.payload.take(),state.cleanup.take())};
        self.finish(py,Err(error),payload,cleanup,cancellation);
    }
    fn result(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let mut state=self.state.lock().unwrap();
        if state.phase==Phase::Done && state.cancelled && state.result.is_none() {
            // Never cache a Python cancellation exception: raising it attaches
            // consumer frames, which can own MM inputs and refer back to us.
            drop(state);
            return Err(PyErr::from_value(py.import("concurrent.futures")?.getattr("CancelledError")?.call0()?));
        }
        // Transfer the owned outcome once. Retaining a raised Python exception
        // here would retain consumer traceback frames and their input views.
        state.result.take().ok_or_else(||PyRuntimeError::new_err("compute outcome not ready or already taken"))?
    }
    fn finish(&self,py:Python<'_>,mut result:PyResult<Py<PyAny>>,payload:Option<Py<PyAny>>,cleanup:Option<Cleanup>,cancellation:bool) {
        // Python refcounts and any local cleanup execute in the business domain.
        // Neither an abandoned observer nor a queue entry owns these inputs now.
        drop(payload);
        let mut cleanup_failed=false;
        if let Some(cleanup)=cleanup {
            let released=match cleanup {
                Cleanup::Python(callback)=>callback.call0(py).map(|_|()),
                Cleanup::Native(callback)=>callback(py),
            };
            if let Err(error)=released {result=Err(error);cleanup_failed=true;}
        }
        let cancelled=cancellation && !cleanup_failed;
        let succeeded=result.is_ok();
        let outcome=if cancelled {drop(result);None} else {Some(result)};
        let waiters={let mut state=self.state.lock().unwrap();
            state.cancelled=cancelled;state.succeeded=succeeded;
            state.result=outcome;state.phase=Phase::Done;std::mem::take(&mut state.waiters)};
        self.changed.notify_all();
        for waiter in waiters {waiter.resolve(());}
    }
}
#[pymethods]
impl QueuedCompute {
    #[new]
    #[pyo3(signature=(payload,business,cleanup=None))]
    fn new(payload:Py<PyAny>,business:PyRef<'_,BusinessSession>,cleanup:Option<Py<PyAny>>)->Self {
        Self {owner:Arc::new(Owner {pid:std::process::id(),state:Mutex::new(State {
            phase:Phase::Queued,payload:Some(payload),cleanup:cleanup.map(Cleanup::Python),result:None,waiters:vec![],cancelled:false,succeeded:false,
        }),changed:Condvar::new(),business:business.clone()})}
    }
    /// The queue may retain an inert ticket after cancellation. Only a successful
    /// original-owner claim permits its payload to enter computation.
    fn claim(&self)->PyResult<bool> {
        self.owner.check()?;let mut state=self.owner.state.lock().unwrap();
        if state.phase!=Phase::Queued {return Ok(false);}
        state.phase=Phase::Running;Ok(true)
    }
    #[getter]
    fn payload(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        self.owner.check()?;let state=self.owner.state.lock().unwrap();
        if state.phase!=Phase::Running {return Err(PyRuntimeError::new_err("compute payload has not been claimed"));}
        Ok(state.payload.as_ref().unwrap().clone_ref(py))
    }
    #[pyo3(signature=(value=None,error=None))]
    fn complete(&self,py:Python<'_>,value:Option<Py<PyAny>>,error:Option<Py<PyAny>>)->PyResult<()> {
        self.owner.check()?;
        let result=match error {Some(error)=>Err(PyErr::from_value(error.bind(py).clone())),None=>Ok(value.unwrap_or_else(||py.None()))};
        let (payload,cleanup)={let mut state=self.owner.state.lock().unwrap();
            if state.phase!=Phase::Running {return Err(PyRuntimeError::new_err("compute completion requires the running owner"));}
            state.phase=Phase::Releasing;(state.payload.take(),state.cleanup.take())};
        self.owner.finish(py,result,payload,cleanup,false);Ok(())
    }
    /// Report an unconfirmed device fence without releasing borrowed inputs or
    /// running their cleanup. The original owner permanently quarantines these
    /// references; a failed observer is not proof of physical completion.
    fn quarantine(&self,py:Python<'_>,error:Py<PyAny>)->PyResult<()> {
        self.owner.check()?;
        let (payload,cleanup)={let mut state=self.owner.state.lock().unwrap();
            if state.phase!=Phase::Running {return Err(PyRuntimeError::new_err("compute quarantine requires the running owner"));}
            state.phase=Phase::Releasing;(state.payload.take(),state.cleanup.take())};
        if let Some(payload)=payload {std::mem::forget(payload);}
        if let Some(cleanup)=cleanup {std::mem::forget(cleanup);}
        self.owner.finish(py,Err(PyErr::from_value(error.bind(py).clone())),None,None,false);Ok(())
    }
    /// Nonblocking cancellation submission. The original result remains pending
    /// until the shared business worker has physically released the queued input.
    fn cancel(&self,py:Python<'_>)->PyResult<bool> {
        self.owner.check()?;
        let error=PyErr::from_value(py.import("concurrent.futures")?.getattr("CancelledError")?.call0()?);
        self.finish_queued(py,error,true)
    }
    /// A rejected submission still has an original completion. Deliver its
    /// error only after the same payload/cleanup fence used by cancellation.
    fn reject(&self,py:Python<'_>,error:Py<PyAny>)->PyResult<bool> {
        self.owner.check()?;
        self.finish_queued(py,PyErr::from_value(error.bind(py).clone()),false)
    }

    fn done(&self)->PyResult<bool> {self.owner.check()?;Ok(self.owner.state.lock().unwrap().phase==Phase::Done)}
    fn successful(&self)->PyResult<bool> {self.owner.check()?;let s=self.owner.state.lock().unwrap();Ok(s.phase==Phase::Done && s.succeeded)}
    fn cancelled(&self)->PyResult<bool> {self.owner.check()?;let s=self.owner.state.lock().unwrap();Ok(s.phase==Phase::Done && s.cancelled)}
    fn discard_result(&self)->PyResult<()> {
        self.owner.check()?;
        let outcome={let mut state=self.owner.state.lock().unwrap();
            if state.phase!=Phase::Done {return Err(PyRuntimeError::new_err("compute is not physically complete"));}
            state.result.take()};
        match outcome {Some(Err(error))=>Err(error),Some(Ok(value))=>{drop(value);Ok(())},None=>Ok(())}
    }
    fn take_result(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        self.owner.check()?;self.owner.result(py)
    }
    #[pyo3(signature=(timeout=None))]
    fn result(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        self.wait(py,timeout)?;self.owner.result(py)
    }
    #[pyo3(signature=(timeout=None))]
    fn wait(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<()> {
        self.owner.check()?;
        let duration=match timeout {Some(v) if v.is_finite() && v>=0.=>Some(Duration::try_from_secs_f64(v).map_err(|_|PyRuntimeError::new_err("compute wait timeout overflow"))?),Some(_)=>return Err(PyRuntimeError::new_err("invalid compute wait timeout")),None=>None};
        let deadline=duration.map(|d|Instant::now().checked_add(d).ok_or_else(||PyRuntimeError::new_err("compute wait deadline overflow"))).transpose()?;
        let ready=py.without_gil(|| {
            let mut state=self.owner.state.lock().unwrap();
            while state.phase!=Phase::Done {
                match deadline {
                    Some(end)=> {let Some(left)=end.checked_duration_since(Instant::now()) else {return false};
                        let (next,wait)=self.owner.changed.wait_timeout(state,left).unwrap();state=next;
                        if wait.timed_out() && state.phase!=Phase::Done {return false;}},
                    None=>state=self.owner.changed.wait(state).unwrap(),
                }
            }true
        });
        if !ready {return Err(PyTimeoutError::new_err("compute wait timed out"));}
        Ok(())
    }
    fn wait_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.owner.check()?;let owner=self.owner.clone();let wait=owner.waiter();
        bound_owned_future_to_python(py,event_loop,port,async move {
            wait.await.ok_or_else(||PyRuntimeError::new_err("compute completion owner stopped"))?;Ok(owner)
        },|_owner,py|Ok(py.None()),|error:PyErr|error,||Ok(()))
    }
}
impl QueuedCompute {
    fn finish_queued(&self,py:Python<'_>,error:PyErr,cancellation:bool)->PyResult<bool> {
        {let mut state=self.owner.state.lock().unwrap();
            if state.phase!=Phase::Queued {return Ok(false);}
            state.phase=Phase::Releasing;state.cancelled=cancellation;}
        let owner=self.owner.clone();
        // Submit before returning; no task can claim this payload after the
        // transition above, and the accepted closure owns physical disposal.
        match self.owner.business.call_native(move |py| {owner.cancel_finish(py,error,cancellation);Ok(())}) {
            Ok(completion)=> {crate::task::Task::spawn_background(async move {let _=completion.await;});Ok(true)},
            Err(error)=> {self.owner.cancel_finish(py,error,false);Ok(true)},
        }
    }
}

#[path="stream_state.rs"]
mod stream_state;
#[path="stream_compute.rs"]
mod stream_compute;
#[cfg(feature="io")]
#[path="compute_executor.rs"]
mod compute_executor;
#[cfg(feature="io")]
pub use compute_executor::{ComputeExecutor,ComputeCapacity};

pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<QueuedCompute>()?;#[cfg(feature="io")]
    {module.add_class::<compute_executor::ComputeExecutor>()?;module.add_class::<compute_executor::ComputeCapacity>()?;}stream_state::register(module)?;stream_compute::register(module)}
