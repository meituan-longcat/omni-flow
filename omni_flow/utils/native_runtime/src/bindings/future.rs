//! Shared loop-neutral Future boundary for all native extensions.
//! Native wake only queues work: it never runs Python on the notifying thread.
//! The operation owner remains responsible for cancellation and physical drain.
use super::python::PythonBoundary as _;
use pyo3::prelude::*;
use std::{future::Future, pin::Pin, sync::{Arc, Mutex, Weak, atomic::{AtomicBool, Ordering}},
          task::{Context, Poll, Wake, Waker}};

mod await_adapter;
pub mod external;
#[cfg(unix)]
mod loop_port;
#[cfg(unix)]
pub use loop_port::NativeCompletionPort;
fn check_future_shutdown(_py:Python<'_>)->PyResult<()> {
    crate::task::checked_compute_host().map(|_|()).map_err(pyo3::exceptions::PyRuntimeError::new_err)
}
pub(super) fn drain_future_workers(py: Python<'_>) -> PyResult<()> {
    check_future_shutdown(py)?;
    py.without_gil(crate::task::drain);
    Ok(())
}
fn shutdown_future_workers(py: Python<'_>) -> PyResult<()> {
    py.without_gil(crate::task::shutdown);
    Ok(())
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    super::host_close::register(module, 0, true, check_future_shutdown)?;
    super::host_close::register(module, 1, true, drain_future_workers)?;
    super::host_close::register(module, 5, false, shutdown_future_workers)?;
    module.add_function(wrap_pyfunction!(super::host_close::close_native_hosts,module)?)?;
    super::errors::register(module)?;
    #[cfg(all(feature="torch-collective",target_os="linux"))]
    super::torch_collective::register(module)?;
    await_adapter::register(module)?;
    #[cfg(unix)]
    super::program::register(module)?;
    module.add_function(wrap_pyfunction!(await_adapter::native_join_owned, module)?)?;
    #[cfg(unix)]
    super::iterator_close::register(module)?;
    #[cfg(unix)]
    crate::bindings::keyed_gate::register(module)?;
    #[cfg(unix)]
    module.add_class::<NativeCompletionPort>()?;
    #[cfg(unix)]
    module.add_class::<crate::bindings::dispatch::NativeDispatchPort>()?;
    Ok(())
}

enum WaitTarget {
    Concurrent(Py<PyAny>),
    Direct(Mutex<Option<Py<await_adapter::NativeResultWait>>>),
    #[cfg(unix)]
    Loop(Mutex<Option<(Py<await_adapter::NativeResultWait>, crate::completion_port::Ticket<PythonCompletion>)>>),
}

type PythonResult = Box<dyn for<'py> FnOnce(Python<'py>) -> PyResult<Py<PyAny>> + Send>;
type NativeFuture = Pin<Box<dyn Future<Output = PythonResult> + Send>>;
pub(crate) struct PythonWait {
    pid: u32,
    future: Mutex<Option<NativeFuture>>,
    target: WaitTarget,
    polling: AtomicBool,
    notified: AtomicBool,
    cancelled: AtomicBool,
    queued: AtomicBool,
}
impl PythonWait {
    fn schedule(self: &Arc<Self>) {
        // A waiter inherited across fork must never touch the parent's locks.
        if self.pid != std::process::id() { return; }
        self.notified.store(true, Ordering::Release);
        if !self.queued.swap(true, Ordering::AcqRel) {
            if !crate::task::enqueue_observer(self.clone()) {
                self.queued.store(false, Ordering::Release);
            }
        }
    }
    pub(crate) fn run_queued(self: &Arc<Self>) {
        if self.pid != std::process::id() { return; }
        self.queued.store(false, Ordering::Release);
        self.poll();
    }
    fn poll(self: &Arc<Self>) {
        if let Some(result) = self.poll_native() {
            let owner = self.clone();
            // Native state has reached completion. GIL acquisition, conversion
            // and user done callbacks belong to a separate execution domain.
            if !crate::task::enqueue_completion(Box::new(move || {
                super::python::with_python(|py| owner.deliver(py, result));
            })) {
                self.polling.store(false, Ordering::Release);
            }
        }
    }
    fn poll_native(self: &Arc<Self>) -> Option<PythonResult> {
        if self.cancelled.load(Ordering::Acquire) {
            return None;
        }
        self.notified.store(true, Ordering::Release);
        if self.polling.swap(true, Ordering::AcqRel) {
            return None;
        }
        loop {
            self.notified.store(false, Ordering::Release);
            let future = self.future.lock().unwrap().take();
            let Some(mut future) = future else {
                self.polling.store(false, Ordering::Release);
                return None;
            };
            let waker = Waker::from(self.clone());
            let mut context = Context::from_waker(&waker);
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                future.as_mut().poll(&mut context)));
            let outcome = outcome.unwrap_or_else(|_| Poll::Ready(Box::new(|_: Python<'_>| {
                Err(pyo3::exceptions::PyRuntimeError::new_err("native bridge future panicked"))
            }) as PythonResult));
            match outcome {
                Poll::Ready(result) => {
                    // Completed frames may retain input views. Release them
                    // before any observer can start its next resource operation.
                    // Conversion owns its result independently. Even a panicked
                    // frame is destroyed detached from Python/the owner loop.
                    drop(future);
                    #[cfg(unix)]
                    if let WaitTarget::Loop(owner) = &self.target {
                        let entry = owner.lock().unwrap().take();
                        if let Some((target, ticket)) = entry {
                            // Only enqueue here. Conversion and all Python
                            // callbacks run when the owner loop drains its fd.
                            // A closed port detaches the observer, not native IO.
                            let _ = ticket.complete(PythonCompletion { target, result });
                        }
                        self.polling.store(false, Ordering::Release);
                        return None;
                    }
                    // Keep the poll owner until conversion/settlement finishes.
                    return Some(result);
                }
                Poll::Pending => {
                    let mut state = self.future.lock().unwrap();
                    if !self.cancelled.load(Ordering::Acquire) {
                        *state = Some(future);
                    } else {
                        drop(state);
                        drop(future);
                    }
                }
            }
            self.polling.store(false, Ordering::Release);
            if !self.notified.load(Ordering::Acquire) || self.polling.swap(true, Ordering::AcqRel) {
                return None;
            }
        }
    }
    fn deliver(&self, py: Python<'_>, result: PythonResult) {
        // Conversion and callbacks run without the future/target mutex held.
        (|| {
            let target = match &self.target {
                #[cfg(unix)]
                WaitTarget::Loop(_) => unreachable!("loop completion handled without Python"),
                WaitTarget::Concurrent(target) => target.bind(py),
                WaitTarget::Direct(owner) => {
                    let target = owner.lock().unwrap().take();
                    if let Some(target) = target {
                        if !target.borrow(py).done() {
                            let _ = await_adapter::NativeResultWait::complete_direct(target.bind(py), result(py));
                        }
                    }
                    return;
                }
            };
            if target
                .call_method0("done")
                .and_then(|value| value.is_truthy())
                .unwrap_or(true)
            {
                return;
            }
            match result(py) {
                Ok(value) => { let _ = target.call_method1("set_result", (value,)); }
                Err(failure) => { let _ = target.call_method1("set_exception", (failure,)); }
            }
        })();
        self.polling.store(false, Ordering::Release);
    }
    fn start<P>(self: &Arc<Self>, py: Python<'_>, pre_poll: P) -> PyResult<()>
    where P: FnOnce() -> PyResult<()> + Send {
        let ready = py.without_gil(|| {
            pre_poll()?;
            Ok::<_, PyErr>(self.poll_native())
        })?;
        if let Some(result) = ready {
            // Native frame destruction already finished while detached.
            self.deliver(py, result);
        }
        Ok(())
    }
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let future = self.future.lock().unwrap().take();
        // Dropping a callback future can reenter Python or native completion.
        drop(future);
        #[cfg(unix)]
        if let WaitTarget::Loop(owner) = &self.target {
            let entry = owner.lock().unwrap().take();
            // Py references defer their decref when dropped without the GIL.
            // Ticket drop releases only the reserved observation slot.
            drop(entry);
        }
        if let WaitTarget::Direct(owner) = &self.target {
            super::python::with_python(|_py| {
                let target = owner.lock().unwrap().take();
                drop(target);
            });
        }
    }
}
#[pyclass(module = "omni_flow.utils.native_runtime")]
struct FutureCancellation {
    task: Weak<PythonWait>,
}
#[pymethods]
impl FutureCancellation {
    fn __call__(&self, py: Python<'_>, future: &Bound<'_, PyAny>) -> PyResult<()> {
        if future.call_method0("cancelled")?.is_truthy()? {
            if let Some(task) = self.task.upgrade() {
                py.without_gil(|| task.cancel());
            }
        }
        Ok(())
    }
}
impl Wake for PythonWait {
    fn wake(self: Arc<Self>) {
        self.schedule();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.schedule();
    }
}
/// Adapt one native observation without transferring operation ownership to Python.
/// `convert` and `exception` are domain adapters, not schedulers or allocators.
pub fn future_to_python<F, T, E, C, M>(
    py: Python<'_>, future: F, convert: C, exception: M,
) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
    C: for<'py> FnOnce(T, Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static,
    M: FnOnce(E) -> PyErr + Send + 'static,
{
    let target = new_future(py)?;
    observe_into(py, &target, future, convert, exception, true)?;
    Ok(target)
}

/// Observe an owned operation without cancelling its native completion/drain.
/// Cancellation affects delivery only; native bookkeeping still reaches terminal.
pub fn owned_future_to_python<F, T, E, C, M>(
    py: Python<'_>, future: F, convert: C, exception: M,
) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static, E: Send + 'static,
    C: for<'py> FnOnce(T, Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static,
    M: FnOnce(E) -> PyErr + Send + 'static,
{
    let target = new_future(py)?;
    observe_into(py, &target, future, convert, exception, false)?;
    Ok(target)
}

/// One shared observer can either detach on waiter cancellation or continue to
/// drain its native owner. The operation's cancellation protocol remains separate.
pub fn observe_into<F, T, E, C, M>(
    py: Python<'_>, target: &Py<PyAny>, future: F, convert: C, exception: M,
    detach_on_cancel: bool,
) -> PyResult<()>
where
    F: Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
    C: for<'py> FnOnce(T, Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static,
    M: FnOnce(E) -> PyErr + Send + 'static,
{
    observe_into_with_pre_poll(py, target, future, convert, exception, detach_on_cancel, || Ok(()))
}

pub fn observe_into_with_pre_poll<F, T, E, C, M, P>(
    py: Python<'_>, target: &Py<PyAny>, future: F, convert: C, exception: M,
    detach_on_cancel: bool, pre_poll: P,
) -> PyResult<()>
where
    F: Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
    C: for<'py> FnOnce(T, Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static,
    M: FnOnce(E) -> PyErr + Send + 'static,
    P: FnOnce() -> PyResult<()> + Send,
{
    let future = async move {
        let result = future.await;
        Box::new(move |py: Python<'_>| match result {
            Ok(value) => convert(value, py),
            Err(failure) => Err(exception(failure)),
        }) as PythonResult
    };
    let task = Arc::new(PythonWait {
        pid: std::process::id(),
        future: Mutex::new(Some(Box::pin(future))),
        target: WaitTarget::Concurrent(target.clone_ref(py)),
        polling: AtomicBool::new(false), notified: AtomicBool::new(false),
        cancelled: AtomicBool::new(false), queued: AtomicBool::new(false),
    });
    if detach_on_cancel {
        let cancellation = Py::new(py, FutureCancellation { task: Arc::downgrade(&task) })?;
        target.bind(py).call_method1("add_done_callback", (cancellation,))?;
    }
    // Register the native waiter before returning and preserve immediately-ready
    // completion. Only subsequent native notifications enqueue work.
    task.start(py, pre_poll)?;
    Ok(())
}

/// Direct owner-loop observer without an intermediate concurrent Future.
pub fn direct_future_to_python<F, T, E, C, M, P>(
    py: Python<'_>, event_loop: Py<PyAny>, future: F, convert: C, exception: M,
    pre_poll: P,
) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
    C: for<'py> FnOnce(T, Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static,
    M: FnOnce(E) -> PyErr + Send + 'static,
    P: FnOnce() -> PyResult<()> + Send,
{
    let target = await_adapter::NativeResultWait::new_direct(py, event_loop)?;
    let future = async move {
        let result = future.await;
        Box::new(move |py: Python<'_>| match result {
            Ok(value) => convert(value, py),
            Err(failure) => Err(exception(failure)),
        }) as PythonResult
    };
    let task = Arc::new(PythonWait {
        pid: std::process::id(),
        future: Mutex::new(Some(Box::pin(future))),
        target: WaitTarget::Direct(Mutex::new(Some(target.clone_ref(py)))),
        polling: AtomicBool::new(false), notified: AtomicBool::new(false),
        cancelled: AtomicBool::new(false), queued: AtomicBool::new(false),
    });
    target.borrow(py).bind_driver(Arc::downgrade(&task));
    // Register the native waiter before returning and preserve immediately-ready
    // completion. Only subsequent native notifications enqueue work.
    task.start(py, pre_poll)?;
    Ok(target.into_any())
}

/// Owned completion payload for an explicitly bound owner-loop port.
/// The binding must call `deliver` on that loop and unregister before closing.
#[cfg(unix)]
pub struct PythonCompletion {
    target: Py<await_adapter::NativeResultWait>,
    result: PythonResult,
}
#[cfg(unix)]
impl PythonCompletion {
    pub fn deliver(self, py: Python<'_>) -> PyResult<()> {
        if !self.target.borrow(py).done() {
            await_adapter::NativeResultWait::complete_on_loop(self.target.bind(py), (self.result)(py))?;
        }
        Ok(())
    }
}

/// Experimental explicit loop binding. Reserve the ticket before starting an
/// observation; port capacity is independent of the native operation's lease.
/// The owner must drain/deliver on `event_loop`, cancel/detach outstanding Python
/// waiters and unregister its reader before closing the port. Closing a port
/// does not settle abandoned waiters. This API does not register or own a loop.
#[cfg(unix)]
pub fn direct_future_to_python_on_port<F, T, E, C, M, P>(
    py: Python<'_>, event_loop: Py<PyAny>,
    ticket: crate::completion_port::Ticket<PythonCompletion>,
    future: F, convert: C, exception: M, pre_poll: P,
) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
    C: for<'py> FnOnce(T, Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static,
    M: FnOnce(E) -> PyErr + Send + 'static,
    P: FnOnce() -> PyResult<()> + Send,
{
    observe_on_port(py, event_loop, ticket, future, convert, exception, pre_poll, true, None)
}

#[cfg(unix)]
fn observe_on_port<F, T, E, C, M, P>(
    py: Python<'_>, event_loop: Py<PyAny>, ticket: crate::completion_port::Ticket<PythonCompletion>,
    future:F, convert:C, exception:M, pre_poll:P, detach_on_cancel:bool, port:Option<&NativeCompletionPort>,
)->PyResult<Py<PyAny>>
where F:Future<Output=Result<T,E>>+Send+'static,T:Send+'static,E:Send+'static,
    C:for<'py> FnOnce(T,Python<'py>)->PyResult<Py<PyAny>>+Send+'static,
    M:FnOnce(E)->PyErr+Send+'static,P:FnOnce()->PyResult<()>+Send,
{
    observe_on_port_with_cancel(py,event_loop,ticket,future,convert,exception,pre_poll,detach_on_cancel,port,None,OwnerCancelPriority::CancelPrimary)
}
#[cfg(unix)]
fn observe_on_port_with_cancel<F, T, E, C, M, P>(
    py: Python<'_>, event_loop: Py<PyAny>,
    ticket: crate::completion_port::Ticket<PythonCompletion>,
    future: F, convert: C, exception: M, pre_poll: P, detach_on_cancel: bool, port: Option<&NativeCompletionPort>,
    owner_cancel: Option<Arc<dyn Fn() + Send + Sync>>,
    priority: OwnerCancelPriority,
) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<T, E>> + Send + 'static,
    T: Send + 'static,
    E: Send + 'static,
    C: for<'py> FnOnce(T, Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static,
    M: FnOnce(E) -> PyErr + Send + 'static,
    P: FnOnce() -> PyResult<()> + Send,
{
    let target = await_adapter::NativeResultWait::new_direct(py, event_loop)?;
    let future = async move {
        let result = future.await;
        Box::new(move |py: Python<'_>| match result {
            Ok(value) => convert(value, py),
            Err(failure) => Err(exception(failure)),
        }) as PythonResult
    };
    let task = Arc::new(PythonWait {
        pid: std::process::id(),
        future: Mutex::new(Some(Box::pin(future))),
        target: WaitTarget::Loop(Mutex::new(Some((target.clone_ref(py), ticket)))),
        polling: AtomicBool::new(false), notified: AtomicBool::new(false),
        cancelled: AtomicBool::new(false), queued: AtomicBool::new(false),
    });
    if let Some(cancel) = owner_cancel { target.borrow(py).bind_owner_cancel_with_priority(cancel,priority); }
    if detach_on_cancel { target.borrow(py).bind_driver(Arc::downgrade(&task)); }
    // Subscription can fail (closed port, weakref creation, wrong thread).
    // Register before polling any native mutation or invoking pre_poll.
    if let Some(port) = port { port.track(py, target.clone_ref(py))?; }
    py.without_gil(|| {
        pre_poll()?;
        if detach_on_cancel { task.poll(); } else { task.schedule(); }
        Ok::<_, PyErr>(())
    })?;
    Ok(target.into_any())
}

#[cfg(unix)]
pub fn bound_future_to_python<F,T,E,C,M,P>(
    py:Python<'_>, event_loop:Py<PyAny>, port:&NativeCompletionPort,
    future:F, convert:C, exception:M, pre_poll:P,
)->PyResult<Py<PyAny>>
where F:Future<Output=Result<T,E>>+Send+'static,T:Send+'static,E:Send+'static,
    C:for<'py> FnOnce(T,Python<'py>)->PyResult<Py<PyAny>>+Send+'static,
    M:FnOnce(E)->PyErr+Send+'static,P:FnOnce()->PyResult<()>+Send,
{
    port.bind_loop(py,&event_loop)?;
    let ticket=port.reserve(py)?;
    let target=observe_on_port(py,event_loop,ticket,future,convert,exception,pre_poll,true,Some(port))?;
    // Preserve eager-ready observations on the submitting owner loop. This
    // performs only nonblocking local delivery, never an RPC readiness query.
    port.drain(py)?;
    Ok(target)
}

/// Owner-loop delivery with native bookkeeping surviving observer cancellation.
#[cfg(unix)]
pub fn bound_owned_future_to_python<F,T,E,C,M,P>(
    py:Python<'_>, event_loop:Py<PyAny>, port:&NativeCompletionPort,
    future:F, convert:C, exception:M, pre_poll:P,
)->PyResult<Py<PyAny>>
where F:Future<Output=Result<T,E>>+Send+'static,T:Send+'static,E:Send+'static,
    C:for<'py> FnOnce(T,Python<'py>)->PyResult<Py<PyAny>>+Send+'static,
    M:FnOnce(E)->PyErr+Send+'static,P:FnOnce()->PyResult<()>+Send,
{
    port.bind_loop(py,&event_loop)?;
    let ticket=port.reserve(py)?;
    let target=observe_on_port(py,event_loop,ticket,future,convert,exception,pre_poll,false,Some(port))?;
    // Preserve eager-ready observations on the submitting owner loop. This
    // performs only nonblocking local delivery, never an RPC readiness query.
    port.drain(py)?;
    Ok(target)
}

/// Terminal precedence for an explicitly owned business/IO barrier. Ordinary
/// observers are unchanged. Actual cleanup failures must win for finalizers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OwnerCancelPriority { CancelPrimary, FailureFirst }

/// An explicit native operation owner may signal cancellation and keep its
/// observer pending until the original physical body finishes. Ordinary
/// observers retain their existing independent detach behavior.
#[cfg(unix)]
pub fn bound_cancellable_owned_future_to_python<F,T,E,C,M,P>(
    py:Python<'_>, event_loop:Py<PyAny>, port:&NativeCompletionPort,
    future:F, convert:C, exception:M, pre_poll:P,
    on_cancel:Arc<dyn Fn() + Send + Sync>,
)->PyResult<Py<PyAny>>
where F:Future<Output=Result<T,E>>+Send+'static,T:Send+'static,E:Send+'static,
    C:for<'py> FnOnce(T,Python<'py>)->PyResult<Py<PyAny>>+Send+'static,
    M:FnOnce(E)->PyErr+Send+'static,P:FnOnce()->PyResult<()>+Send,
{
    bound_cancellable_owned_future_to_python_with_priority(py,event_loop,port,future,convert,exception,pre_poll,on_cancel,OwnerCancelPriority::CancelPrimary)
}

/// Physical completion still owns the result after cancellation. The typed
/// priority belongs to this operation; it never changes other observers.
#[cfg(unix)]
pub fn bound_cancellable_owned_future_to_python_with_priority<F,T,E,C,M,P>(
    py:Python<'_>, event_loop:Py<PyAny>, port:&NativeCompletionPort,
    future:F, convert:C, exception:M, pre_poll:P,
    on_cancel:Arc<dyn Fn() + Send + Sync>, priority:OwnerCancelPriority,
)->PyResult<Py<PyAny>>
where F:Future<Output=Result<T,E>>+Send+'static,T:Send+'static,E:Send+'static,
    C:for<'py> FnOnce(T,Python<'py>)->PyResult<Py<PyAny>>+Send+'static,
    M:FnOnce(E)->PyErr+Send+'static,P:FnOnce()->PyResult<()>+Send,
{
    port.bind_loop(py,&event_loop)?;
    let ticket=port.reserve(py)?;
    let target=observe_on_port_with_cancel(py,event_loop,ticket,future,convert,exception,pre_poll,
        false,Some(port),Some(on_cancel),priority)?;
    port.drain(py)?;
    Ok(target)
}

pub fn new_future(py: Python<'_>) -> PyResult<Py<PyAny>> {
    Ok(py.import("concurrent.futures")?.getattr("Future")?.call0()?.unbind())
}

/// Strict settlement preserves InvalidStateError for callers with an exactly-once contract.
pub fn settle(target: &Bound<'_, PyAny>, result: PyResult<Py<PyAny>>) -> PyResult<()> {
    match result {
        Ok(value) => { target.call_method1("set_result", (value,))?; }
        Err(error) => { target.call_method1("set_exception", (error,))?; }
    }
    Ok(())
}

/// Observer delivery may race caller cancellation. Never overwrite a terminal future.
pub fn settle_if_pending(target: &Bound<'_, PyAny>, result: PyResult<Py<PyAny>>) -> PyResult<bool> {
    if target.call_method0("done")?.is_truthy()? { return Ok(false); }
    settle(target, result)?;
    Ok(true)
}

#[cfg(test)]
mod tests;

impl crate::task::ReadyWork for PythonWait {
    fn run(self: Arc<Self>) { self.run_queued(); }
}
