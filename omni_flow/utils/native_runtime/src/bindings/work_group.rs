//! Owned asynchronous business callbacks and readiness over the existing
//! dispatcher, receipt and CompletionPort. No executor or MM resource owner.
use super::{dispatch::NativeDispatchPort, future::{NativeCompletionPort,
    bound_future_to_python, bound_cancellable_owned_future_to_python_with_priority,
    OwnerCancelPriority}};
use crate::{io::receipt::Receipt,promise::{promise,Resolver}};
use parking_lot::Mutex;
use pyo3::{prelude::*,exceptions::{PyRuntimeError,PyValueError}};
use std::sync::{Arc,atomic::{AtomicBool,Ordering}};

type Outcome=Arc<PyResult<Py<PyAny>>>;
/// Arguments travel with the actual bound method. No Python partial, extra
/// dispatcher, or independently cancellable owner is introduced.
pub struct Call {
    callback:Py<PyAny>,
    args:Option<Py<pyo3::types::PyTuple>>,
    kwargs:Option<Py<pyo3::types::PyDict>>,
}
impl Call {
    pub fn new(callback:Py<PyAny>)->Self {Self {callback,args:None,kwargs:None}}
    pub fn with_args(callback:Py<PyAny>,args:Py<pyo3::types::PyTuple>,kwargs:Option<Py<pyo3::types::PyDict>>)->Self {
        Self {callback,args:Some(args),kwargs}
    }
    fn invoke(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let empty=pyo3::types::PyTuple::empty(py);
        self.callback.bind(py).call(self.args.as_ref().map(|args|args.bind(py)).unwrap_or(&empty),
            self.kwargs.as_ref().map(|kwargs|kwargs.bind(py))).map(Bound::unbind)
    }
    fn in_context(&self,py:Python<'_>,context:&Py<PyAny>)->PyResult<Py<PyAny>> {
        let mut args=vec![self.callback.clone_ref(py)];
        if let Some(values)=&self.args {args.extend(values.bind(py).iter().map(Bound::unbind));}
        context.bind(py).call_method("run",pyo3::types::PyTuple::new(py,args)?,
            self.kwargs.as_ref().map(|kwargs|kwargs.bind(py))).map(Bound::unbind)
    }
}
type Chain=Vec<(bool,Call)>;
fn plain_chains(chains:Vec<Vec<(bool,Py<PyAny>)>>)->Vec<Chain> {
    chains.into_iter().map(|chain|chain.into_iter().map(|(kind,callback)|(kind,Call::new(callback))).collect()).collect()
}
struct Changed {revision:u64,receipt:Receipt<()>,resolver:Resolver<()>}
impl Default for Changed {
    fn default()->Self {let (resolver,pending)=promise();Self {revision:0,receipt:Receipt::new(pending),resolver}}
}
impl Changed {
    fn pulse(state:&Mutex<Self>) {
        let (resolver,pending)=promise();
        let previous={let mut state=state.lock();state.revision=state.revision.wrapping_add(1);
            state.receipt=Receipt::new(pending);std::mem::replace(&mut state.resolver,resolver)};
        previous.resolve(());
    }
}
struct Binding {port:Py<NativeDispatchPort>,event_loop:Py<PyAny>,close:crate::close_service::Close}
#[pyclass(name="NativeWorkGroup",frozen)]
pub struct Group {pid:u32,sealed:AtomicBool,binding:Mutex<Option<Binding>>,changed:Arc<Mutex<Changed>>}
#[pyclass]
struct Awaitable {value:Option<Py<PyAny>>}
#[pyclass]
struct AsyncCallback {callback:Call}
#[pyclass(frozen)]
struct ContextCallback {callback:Py<PyAny>,context:Py<PyAny>}
#[pymethods]
impl ContextCallback {
    #[pyo3(signature=(*args,**kwargs))]
    fn __call__(&self,py:Python<'_>,args:Py<pyo3::types::PyTuple>,kwargs:Option<Py<pyo3::types::PyDict>>)->PyResult<Py<PyAny>> {
        Call::with_args(self.callback.clone_ref(py),args,kwargs).in_context(py,&self.context)
    }
    fn __traverse__(&self,visit:pyo3::class::gc::PyVisit<'_>)->Result<(),pyo3::class::gc::PyTraverseError> {
        visit.call(&self.callback)?;visit.call(&self.context)?;Ok(())
    }
}
/// Bind an actual synchronous business projection to its original Context.
/// This replaces functools.partial(context.run, callback), not an executor.
pub fn bind_context_callback(py:Python<'_>,callback:Py<PyAny>,context:Py<PyAny>)->PyResult<Py<PyAny>> {
    Ok(Py::new(py,ContextCallback {callback,context})?.into_any())
}
#[pymethods]
impl AsyncCallback {
    fn __call__(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.callback.invoke(py)?;
        if !py.import("inspect")?.call_method1("isawaitable",(value.bind(py),))?.is_truthy()? {
            return Err(pyo3::exceptions::PyTypeError::new_err("async business callback must return an awaitable"));
        }
        Ok(value)
    }
}
pub fn invoke_async_in_context(py:Python<'_>,context:&Py<PyAny>,callback:Py<PyAny>)->PyResult<Py<PyAny>> {
    invoke_call_in_context(py,context,Call::new(callback))
}
fn invoke_call_in_context(py:Python<'_>,context:&Py<PyAny>,callback:Call)->PyResult<Py<PyAny>> {
    let callback=Py::new(py,AsyncCallback {callback})?;
    Ok(py.import("omni_flow.utils.native_runtime.calls")?.call_method1(
        "invoke_on_loop_in_context",(context.bind(py),callback))?.unbind())
}
#[pymethods]
impl Awaitable {
    fn __call__(&mut self)->PyResult<Py<PyAny>> {
        self.value.take().ok_or_else(||PyRuntimeError::new_err("business awaitable was already submitted"))
    }
}
#[pyclass(name="NativeWork",frozen)]
pub struct Work {pid:u32,outcome:Arc<Mutex<Option<Outcome>>>,receipt:Receipt<Outcome>,
    cancellation:Option<Arc<super::dispatch::DispatchCancellation>>,cancel_requested:Arc<AtomicBool>}
fn check_pid(pid:u32)->PyResult<()> {
    if pid!=std::process::id() {return Err(PyRuntimeError::new_err("native work owner inherited across fork"));}Ok(())
}
impl Drop for Group {
    fn drop(&mut self) {if self.pid!=std::process::id() {
        std::mem::forget(self.binding.get_mut().take());std::mem::forget(self.changed.clone());
    }}
}
impl Drop for Work {
    fn drop(&mut self) {if self.pid!=std::process::id() {
        std::mem::forget(self.outcome.clone());std::mem::forget(self.receipt.clone());
        std::mem::forget(self.cancellation.take());
    }}
}
fn project(outcome:&Outcome,py:Python<'_>)->PyResult<Py<PyAny>> {
    match outcome.as_ref() {Ok(value)=>Ok(value.clone_ref(py)),Err(error)=>Err(error.clone_ref(py))}
}
fn completion_lost(message:impl Into<String>)->PyErr {
    let message=message.into();
    super::python::with_python(|py| {
        py.import("omni_flow.utils.native_runtime.errors")
            .and_then(|module|module.getattr("EngineTerminalUnconfirmed"))
            .and_then(|class|class.call1((message,)))
            .map(PyErr::from_value).unwrap_or_else(|error|error)
    })
}
impl Work {
    /// Share the original physical receipt with another native lifecycle owner.
    /// Observers must not turn cancellation into completion of accepted work.
    pub fn completion(&self)->PyResult<Receipt<Arc<PyResult<Py<PyAny>>>>> {
        check_pid(self.pid)?;
        Ok(self.receipt.clone())
    }
}
#[pymethods]
impl Work {
    fn request_cancel(&self)->PyResult<()> {
        check_pid(self.pid)?;
        let cancel=self.cancellation.as_ref().ok_or_else(||PyValueError::new_err("native lifecycle sequence cannot be cancelled independently"))?;
        self.cancel_requested.store(true,Ordering::Release);
        if self.outcome.lock().is_none() {cancel.cancel();}
        Ok(())
    }
    #[getter]
    fn cancel_requested(&self)->PyResult<bool> {check_pid(self.pid)?;Ok(self.cancel_requested.load(Ordering::Acquire))}
    fn cancel_join_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        check_pid(self.pid)?;
        let cancellation=self.cancellation.clone().ok_or_else(||PyValueError::new_err("work has no business cancellation binding"))?;
        let requested=self.cancel_requested.clone();
        let receipt=self.receipt.clone();
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            receipt.observe(true).await.map_err(|e|completion_lost(e.to_string()))?
                .ok_or_else(||completion_lost("native business receipt was lost"))
        },|value,py|project(&value,py),|error|error,||Ok(()),Arc::new(move|| {
            requested.store(true,Ordering::Release);cancellation.cancel();
        }),OwnerCancelPriority::FailureFirst)
    }
    pub fn done(&self)->PyResult<bool> {check_pid(self.pid)?;Ok(self.outcome.lock().is_some())}
    pub fn succeeded(&self)->PyResult<bool> {check_pid(self.pid)?;Ok(self.outcome.lock().as_ref().is_some_and(|value|value.is_ok()))}
    pub fn result(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        check_pid(self.pid)?;
        let result=self.outcome.lock().clone().ok_or_else(||PyRuntimeError::new_err("native business work is pending"))?;
        project(&result,py)
    }
    fn cancelled(&self,py:Python<'_>)->PyResult<bool> {
        check_pid(self.pid)?;
        let outcome=self.outcome.lock().clone();
        match outcome {
            Some(outcome)=>match outcome.as_ref() {
                Err(error)=>error.value(py).is_instance(&py.import("asyncio")?.getattr("CancelledError")?),
                _=>Ok(false),
            },None=>Ok(false),
        }
    }
    fn wait_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        check_pid(self.pid)?;
        let receipt=self.receipt.clone();
        // Observation cancellation never cancels accepted business.
        bound_future_to_python(py,event_loop,port,async move {
            receipt.observe(true).await.map_err(|e|completion_lost(e.to_string()))?
                .ok_or_else(||completion_lost("native business receipt was lost"))
        },|value,py|project(&value,py),|error|error,||Ok(()))
    }
    fn join_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        check_pid(self.pid)?;
        let receipt=self.receipt.clone();
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            receipt.observe(true).await.map_err(|e|completion_lost(e.to_string()))?
                .ok_or_else(||completion_lost("native business receipt was lost"))
        },|value,py|project(&value,py),|error|error,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
    fn drain_async(&self,py:Python<'_>,unknown:Vec<Py<PyAny>>,settled:Vec<Py<PyAny>>,
        event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        check_pid(self.pid)?;
        let types=super::errors::PhysicalFailureTypes::new(py,unknown,settled)?;
        let receipt=self.receipt.clone();
        bound_future_to_python(py,event_loop,port,async move {
            receipt.observe(true).await.map_err(|e|completion_lost(e.to_string()))?
                .ok_or_else(||completion_lost("native business receipt was lost"))
        },move|value,py| {
            if let Err(error)=value.as_ref() {
                if types.unconfirmed(py,error)? {return Err(error.clone_ref(py));}
            }
            Ok(py.None())
        },|error|error,||Ok(()))
    }
}
#[pymethods]
impl Group {
    #[new]
    fn new()->Self {Self {pid:std::process::id(),sealed:AtomicBool::new(false),binding:Mutex::new(None),changed:Arc::default()}}
    #[getter]
    pub fn revision(&self)->PyResult<u64> {check_pid(self.pid)?;Ok(self.changed.lock().revision)}
    pub fn set(&self)->PyResult<()> {check_pid(self.pid)?;Changed::pulse(&self.changed);Ok(())}
    pub fn submit(&self,py:Python<'_>,awaitable:Py<PyAny>,event_loop:Py<PyAny>)->PyResult<Work> {
        check_pid(self.pid)?;
        let inspect=py.import("inspect")?;
        if !inspect.call_method1("isawaitable",(awaitable.bind(py),))?.is_truthy()? {
            return Err(PyValueError::new_err("native work requires an asynchronous business awaitable"));
        }
        let rejected=awaitable.clone_ref(py);
        let result=(|| {
        let sender=self.sender(py,&event_loop)?;
        let context=py.import("contextvars")?.call_method0("copy_context")?.unbind();
        let callback=Py::new(py,Awaitable {value:Some(awaitable)})?;
        let invoke=py.import("omni_flow.utils.native_runtime.calls")?.getattr("invoke_on_loop_in_context")?.unbind();
        let outcome=Arc::new(Mutex::new(None));let result=outcome.clone();let changed=self.changed.clone();
        if self.sealed.load(Ordering::Acquire) {return Err(PyRuntimeError::new_err("native work admission is closed"));}
        let dispatched=sender.call_async(move|py|invoke.call1(py,(context,callback)),move|_,value| {
            let completed=Arc::new(value);
            *result.lock()=Some(completed.clone());Changed::pulse(&changed);completed
        }).map_err(PyRuntimeError::new_err)?;
        Ok(Work {pid:self.pid,outcome,receipt:Receipt::new(dispatched.result),cancellation:Some(dispatched.cancellation),cancel_requested:Arc::default()})
        })();
        if result.is_err() && inspect.call_method1("iscoroutine",(rejected.bind(py),))?.is_truthy()? {
            // Admission failed before the dispatcher accepted physical work.
            // Close an unstarted coroutine; never cancel an existing Future.
            let _=rejected.call_method0(py,"close");
        }
        result
    }
    pub fn start_calls(&self,py:Python<'_>,callbacks:Vec<Py<PyAny>>,event_loop:Py<PyAny>)->PyResult<Work> {
        self.sequence(py,callbacks,event_loop,false,None)
    }
    /// One dependent chain; propagate the first failure and skip successors.
    fn start_chain(&self,py:Python<'_>,steps:Vec<(bool,Py<PyAny>)>,event_loop:Py<PyAny>)->PyResult<Work> {
        self.sequence_chains(py,plain_chains(vec![steps]),Vec::new(),event_loop,false,None)
    }
    fn cleanup_calls(&self,py:Python<'_>,callbacks:Vec<Py<PyAny>>,event_loop:Py<PyAny>)->PyResult<Work> {
        self.sequence(py,callbacks,event_loop,true,None)
    }
    /// Ordered cleanup chains: failure skips only its dependent successors.
    /// Async steps are business IO; local steps are short owner-loop projections
    /// and must not return awaitables or perform blocking computation/IO.
    /// `after` depends on every cleanup chain completing successfully. A failed
    /// chain still permits independent peers to drain, but cannot retire their
    /// shared infrastructure. Both phases retain the same physical Work receipt.
    #[pyo3(signature=(prior,chains,unknown,settled,event_loop,after=None))]
    fn cleanup_chains(&self,py:Python<'_>,prior:Option<&Work>,chains:Vec<Vec<(bool,Py<PyAny>)>>,
        unknown:Vec<Py<PyAny>>,settled:Vec<Py<PyAny>>,event_loop:Py<PyAny>,
        after:Option<Vec<Vec<(bool,Py<PyAny>)>>>)->PyResult<Work> {
        self.cleanup_bound_chains(py,prior,plain_chains(chains),unknown,settled,event_loop,plain_chains(after.unwrap_or_default()))
    }
    pub fn drain_then_calls(&self,py:Python<'_>,prior:&Work,callbacks:Vec<Py<PyAny>>,
        unknown:Vec<Py<PyAny>>,settled:Vec<Py<PyAny>>,event_loop:Py<PyAny>)->PyResult<Work> {
        self.drain_then_bound_calls(py,prior,callbacks.into_iter().map(Call::new).collect(),unknown,settled,event_loop)
    }
    #[pyo3(signature=(revision,timeout,event_loop,port))]
    pub fn wait_change_async(&self,py:Python<'_>,revision:u64,timeout:Option<f64>,event_loop:Py<PyAny>,port:&NativeCompletionPort)
        ->PyResult<Py<PyAny>> {
        check_pid(self.pid)?;
        if timeout.is_some_and(|value|!value.is_finite() || value<0.) {return Err(PyValueError::new_err("invalid work observation timeout"));}
        let receipt={let state=self.changed.lock();(state.revision==revision).then(||state.receipt.clone())};
        bound_future_to_python(py,event_loop,port,async move {
            if let Some(receipt)=receipt {
                if let Some(seconds)=timeout {
                    let deadline=crate::io::timeout_future(std::time::Duration::from_secs_f64(seconds),receipt.observe(true))
                        .map_err(|e|PyRuntimeError::new_err(e.to_string()))?;
                    if let Ok(result)=deadline.await {result.map_err(|e|PyRuntimeError::new_err(e.to_string()))?;}
                } else {receipt.observe(true).await.map_err(|e|PyRuntimeError::new_err(e.to_string()))?;}
            }
            Ok::<(),PyErr>(())
        },|_,py|Ok(py.None()),|error|error,||Ok(()))
    }
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        check_pid(self.pid)?;
        self.ensure_external_close(py)?;
        self.sealed.store(true,Ordering::Release);
        let binding=self.binding.lock().as_ref().map(|binding|(
            binding.port.clone_ref(py),binding.event_loop.clone_ref(py),binding.close.clone()));
        let close=match binding {
            Some((owner,owner_loop,close)) if !owner.borrow(py).retire_closed_idle(py,&owner_loop)?=>Some(close),
            _=>None,
        };
        bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,async move {
            if let Some(close)=close {close().await?;}Ok::<(),String>(())
        },|_,py|Ok(py.None()),PyRuntimeError::new_err,||Ok(()),Arc::new(||{}),OwnerCancelPriority::FailureFirst)
    }
    fn ensure_external_close(&self,py:Python<'_>)->PyResult<()> {
        check_pid(self.pid)?;
        let port=self.binding.lock().as_ref().map(|binding|binding.port.clone_ref(py));
        if let Some(port)=port {port.borrow(py).ensure_external_close(py)?;}
        Ok(())
    }
}
pub fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<Group>()?;module.add_class::<Work>()}

impl Group {
    pub fn start_bound_calls(&self,py:Python<'_>,callbacks:Vec<Call>,event_loop:Py<PyAny>)->PyResult<Work> {
        self.bound_sequence(py,callbacks,event_loop,false,None)
    }
    pub fn start_bound_calls_in_context(&self,py:Python<'_>,callbacks:Vec<Call>,event_loop:Py<PyAny>,context:Py<PyAny>)->PyResult<Work> {
        self.sequence_chains_in_context(py,vec![callbacks.into_iter().map(|callback|(true,callback)).collect()],
            Vec::new(),event_loop,false,None,context)
    }
    pub fn drain_then_bound_calls(&self,py:Python<'_>,prior:&Work,callbacks:Vec<Call>,
        unknown:Vec<Py<PyAny>>,settled:Vec<Py<PyAny>>,event_loop:Py<PyAny>)->PyResult<Work> {
        check_pid(prior.pid)?;
        let types=super::errors::PhysicalFailureTypes::new(py,unknown,settled)?;
        self.bound_sequence(py,callbacks,event_loop,false,Some((prior.receipt.clone(),types)))
    }
    pub fn cleanup_bound_chains(&self,py:Python<'_>,prior:Option<&Work>,chains:Vec<Chain>,
        unknown:Vec<Py<PyAny>>,settled:Vec<Py<PyAny>>,event_loop:Py<PyAny>,after:Vec<Chain>)->PyResult<Work> {
        let prerequisite=if let Some(prior)=prior {
            check_pid(prior.pid)?;
            Some((prior.receipt.clone(),super::errors::PhysicalFailureTypes::new(py,unknown,settled)?))
        } else {None};
        self.sequence_chains(py,chains,after,event_loop,true,prerequisite)
    }
    /// Bind a business callback now, invoke it only after the native caller's
    /// prerequisite settles. The original dispatcher owns its physical drain.
    pub fn deferred_callback(&self,py:Python<'_>,event_loop:&Py<PyAny>,callback:Py<PyAny>)
        ->PyResult<impl std::future::Future<Output=PyResult<Py<PyAny>>>+Send+'static> {
        if !callback.bind(py).is_callable() {return Err(PyValueError::new_err("native callback must be callable"));}
        let sender=self.sender(py,event_loop)?;
        let context=py.import("contextvars")?.call_method0("copy_context")?.unbind();
        let activity=sender.hold_native().map_err(PyRuntimeError::new_err)?;
        Ok(async move {
            let result=match sender.call_async(move|py|invoke_async_in_context(py,&context,callback),|_,value|value) {
                Ok(pending)=>pending.result.await.unwrap_or_else(||Err(completion_lost("deferred business completion was lost"))),
                Err(error)=>Err(PyRuntimeError::new_err(error)),
            };
            drop(activity);
            result
        })
    }
    pub fn sender(&self,py:Python<'_>,event_loop:&Py<PyAny>)->PyResult<super::dispatch::DispatchSender> {
        check_pid(self.pid)?;
        if self.sealed.load(Ordering::Acquire) {return Err(PyRuntimeError::new_err("native work admission is closed"));}
        let previous={let binding=self.binding.lock();binding.as_ref()
            .filter(|binding|binding.event_loop.as_ptr()!=event_loop.as_ptr())
            .map(|binding|(binding.port.clone_ref(py),binding.event_loop.clone_ref(py)))};
        if let Some((port,old_loop))=previous {
            if !port.borrow(py).retire_closed_idle(py,&old_loop)? {
                return Err(PyValueError::new_err("work group belongs to another owner loop"));
            }
            let old={let mut binding=self.binding.lock();
                if binding.as_ref().is_some_and(|binding|binding.port.as_ptr()==port.as_ptr()) {binding.take()} else {None}};
            drop(old);
        }
        let missing=self.binding.lock().is_none();
        if missing {
            let port=NativeDispatchPort::install_on_owner(py,event_loop.clone_ref(py))?;
            let close=NativeDispatchPort::close_action(py,port.clone_ref(py),event_loop.clone_ref(py))?;
            let mut binding=self.binding.lock();
            if binding.is_some() {
                drop(binding);NativeDispatchPort::abort_unstarted(py,&port,event_loop)?;
            } else {*binding=Some(Binding {port,event_loop:event_loop.clone_ref(py),close});}
        }
        if self.sealed.load(Ordering::Acquire) {return Err(PyRuntimeError::new_err("native work admission is closed"));}
        let binding=self.binding.lock();let binding=binding.as_ref().expect("bound callback owner");
        if binding.event_loop.as_ptr()!=event_loop.as_ptr() {return Err(PyValueError::new_err("work group belongs to another owner loop"));}
        let sender=binding.port.borrow(py).sender()?;Ok(sender)
    }
    fn sequence(&self,py:Python<'_>,callbacks:Vec<Py<PyAny>>,event_loop:Py<PyAny>,cleanup:bool,
        prerequisite:Option<(Receipt<Outcome>,super::errors::PhysicalFailureTypes)>)->PyResult<Work> {
        self.bound_sequence(py,callbacks.into_iter().map(Call::new).collect(),event_loop,cleanup,prerequisite)
    }
    fn bound_sequence(&self,py:Python<'_>,callbacks:Vec<Call>,event_loop:Py<PyAny>,cleanup:bool,
        prerequisite:Option<(Receipt<Outcome>,super::errors::PhysicalFailureTypes)>)->PyResult<Work> {
        let chains=if cleanup {callbacks.into_iter().map(|callback|vec![(true,callback)]).collect()}
            else {vec![callbacks.into_iter().map(|callback|(true,callback)).collect()]};
        self.sequence_chains(py,chains,Vec::new(),event_loop,cleanup,prerequisite)
    }
    fn sequence_chains(&self,py:Python<'_>,chains:Vec<Chain>,
        after:Vec<Chain>,event_loop:Py<PyAny>,cleanup:bool,
        prerequisite:Option<(Receipt<Outcome>,super::errors::PhysicalFailureTypes)>)->PyResult<Work> {
        let context=py.import("contextvars")?.call_method0("copy_context")?.unbind();
        self.sequence_chains_in_context(py,chains,after,event_loop,cleanup,prerequisite,context)
    }
    fn sequence_chains_in_context(&self,py:Python<'_>,chains:Vec<Chain>,
        after:Vec<Chain>,event_loop:Py<PyAny>,cleanup:bool,
        prerequisite:Option<(Receipt<Outcome>,super::errors::PhysicalFailureTypes)>,context:Py<PyAny>)->PyResult<Work> {
        let sender=self.sender(py,&event_loop)?;
        for (_,callback) in chains.iter().chain(after.iter()).flatten() {
            if !callback.callback.bind(py).is_callable() {return Err(PyValueError::new_err("native sequence requires business callbacks"));}
        }
        let context=Arc::new(context);
        let activity=sender.hold_native().map_err(PyRuntimeError::new_err)?;
        let outcome=Arc::new(Mutex::new(None));let result=outcome.clone();let changed=self.changed.clone();
        let pending=crate::task::submit_owned(async move {
            let mut failures=Vec::new();
            if let Some((receipt,types))=prerequisite {
                let drained=match receipt.observe(true).await {
                    Ok(Some(outcome))=>super::python::with_python(|py| {
                        if let Err(error)=outcome.as_ref() {
                            if types.unconfirmed(py,error)? {return Err(error.clone_ref(py));}
                        }
                        Ok(())
                    }),
                    _=>Err(completion_lost("prerequisite physical completion was lost")),
                };
                if let Err(error)=drained {failures.push(error);}
            }
            for chains in [chains,after] {
            if !failures.is_empty() {break;}
            for chain in chains {
                for (asynchronous,callback) in chain {
                    let context=context.clone();
                    let completed=if asynchronous {
                        match sender.call_async(move|py|invoke_call_in_context(py,&context,callback),|_,value|value) {
                            Ok(pending)=>pending.result.await.unwrap_or_else(||Err(completion_lost("sequence business completion was lost"))),
                            Err(error)=>Err(PyRuntimeError::new_err(error)),
                        }
                    } else {
                        match sender.call_value(move|py| {
                            let value=callback.in_context(py,&context)?;
                            let inspect=py.import("inspect")?;
                            if inspect.call_method1("isawaitable",(value.bind(py),))?.is_truthy()? {
                                if inspect.call_method1("iscoroutine",(value.bind(py),))?.is_truthy()? {let _=value.call_method0(py,"close");}
                                return Err(pyo3::exceptions::PyTypeError::new_err("local projection must not return an awaitable"));
                            }
                            Ok(value)
                        }) {
                            Ok(pending)=>pending.await.unwrap_or_else(||Err(completion_lost("sequence local projection completion was lost"))),
                            Err(error)=>Err(PyRuntimeError::new_err(error)),
                        }
                    };
                    if let Err(error)=completed {failures.push(error);break;}
                }
                if !cleanup && !failures.is_empty() {break;}
            }
            }
            let completed=Arc::new(super::python::with_python(|py| {
                if cleanup {
                    pyo3::types::PyList::new(py,failures.into_iter().map(|error|error.into_value(py)))
                        .map(|values|values.into_any().unbind())
                } else if let Some(error)=failures.into_iter().next() {Err(error)} else {Ok(py.None())}
            }));
            *result.lock()=Some(completed.clone());Changed::pulse(&changed);
            drop(activity);completed
        }).map_err(PyRuntimeError::new_err)?;
        Ok(Work {pid:self.pid,outcome,receipt:Receipt::new(pending),cancellation:None,cancel_requested:Arc::default()})
    }
}
