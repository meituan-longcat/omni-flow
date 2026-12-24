//! Fixed native workers for opaque SDK calls and synchronous iterator steps.
//! Each worker retains its Python thread state; each stream stays on one worker.
use crate::bindings::python::PythonBoundary as _;
use pyo3::{
    exceptions::{PyAttributeError, PyRuntimeError, PyStopIteration},
    prelude::*,
    types::{PyAny, PyDict, PyTuple},
};
use std::sync::{
    atomic::{AtomicBool,Ordering},
    Arc, Condvar, Mutex,
};

type PythonJob = Box<dyn for<'py> FnOnce(Python<'py>) + Send>;
enum Job {
    Python(PythonJob), Native(Box<dyn FnOnce()+Send>),
    Bind(Arc<Mutex<Assignment>>, Box<Job>),
}
// Binding happens when a free worker claims the first job, not when a session
// is created. Subsequent submissions wait here until that claim, then keep
// their original global submission order on the selected worker.
#[derive(Default)]
struct Assignment { owner: Option<usize>, pending: Vec<(u64, Job)>, submitted: bool }

thread_local! {static WORKER_DOMAIN:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};}
thread_local! {static WORKER_INDEX:std::cell::Cell<Option<usize>>=const {std::cell::Cell::new(None)};}
struct Jobs {
    pinned: Vec<std::collections::VecDeque<(u64, Job)>>,
    shared: std::collections::VecDeque<(u64, Job)>,
    serial: u64,
    waiting: Vec<bool>,
    closed: bool,
}
impl Jobs {
    fn take(&mut self,index:usize)->Option<Job> {
        // Preserve the former global FIFO among work eligible for this worker,
        // without scanning jobs pinned to other workers or waking all of them.
        let pinned=self.pinned[index].front().map(|(serial,_)|*serial);
        let shared=self.shared.front().map(|(serial,_)|*serial);
        let queue=if pinned.is_some_and(|value|shared.is_none_or(|shared|value<shared)) {
            &mut self.pinned[index]
        } else {&mut self.shared};
        let (_, job) = queue.pop_front()?;
        Some(match job {
            Job::Bind(assignment, job) => {
                let mut assignment = assignment.lock().unwrap();
                assignment.owner = Some(index);
                if !assignment.pending.is_empty() {
                    let interleaved = self.pinned[index].back().is_some_and(|(serial, _)|
                        *serial > assignment.pending[0].0);
                    self.pinned[index].extend(std::mem::take(&mut assignment.pending));
                    if interleaved {
                        self.pinned[index].make_contiguous().sort_unstable_by_key(|(serial, _)| *serial);
                    }
                }
                *job
            }
            job => job,
        })
    }
}
pub(super) struct Executor {
    queue: Arc<(Mutex<Jobs>, Vec<Condvar>)>,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    shutdown_failed: AtomicBool,
}
impl Executor {
    fn new() -> Result<Self, String> { Self::with_workers(4) }
    pub(super) fn with_workers(count: usize) -> Result<Self, String> {
        if count == 0 { return Err("native worker capacity must be positive".into()); }
        let queue = Arc::new((
            Mutex::new(Jobs {
                pinned: (0..count).map(|_|Default::default()).collect(), shared: Default::default(),
                serial: 0, waiting: vec![false; count], closed: false,
            }),
            (0..count).map(|_| Condvar::new()).collect::<Vec<_>>(),
        ));
        let mut workers = Vec::new();
        for index in 0..count {
            let shared = queue.clone();
            match std::thread::Builder::new()
                .name(format!("control-flow-sdk-{index}"))
                .spawn(move || {
                    WORKER_DOMAIN.set(Arc::as_ptr(&shared) as usize);
                    WORKER_INDEX.set(Some(index));
                    crate::bindings::python::with_python(|py| loop {
                        let job = py.without_gil(|| loop {
                            let next={
                                let mut jobs=shared.0.lock().unwrap();
                                loop {
                                    if let Some(job)=jobs.take(index) {break Some(job);}
                                    if jobs.closed {break None;}
                                    jobs.waiting[index]=true;
                                    jobs=shared.1[index].wait(jobs).unwrap();
                                    jobs.waiting[index]=false;
                                }
                            };
                            match next {
                                Some(Job::Native(run))=>{let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));},
                                Some(Job::Python(run))=>break Some(run),
                                None=>break None,
                                Some(Job::Bind(..))=>unreachable!("binding resolved while dequeuing"),
                            }
                        });
                        let Some(job) = job else {
                            break;
                        };
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(py)));
                    });
                })
            {
                Ok(worker) => workers.push(worker),
                Err(error) => {
                    queue.0.lock().unwrap().closed = true;
                    for ready in &queue.1 {ready.notify_all();}
                    // The caller may own the interpreter while workers attach.
                    crate::bindings::python::with_python(|py| py.without_gil(|| {
                        for worker in workers { let _ = worker.join(); }
                    }));
                    return Err(error.to_string());
                }
            }
        }
        Ok(Self {
            queue,
            workers: Mutex::new(workers),
            shutdown_failed: AtomicBool::new(false),
        })
    }
    pub(super) fn is_sealed(&self) -> bool { self.queue.0.lock().unwrap().closed }
    pub(super) fn seal(&self) {
        self.queue.0.lock().unwrap().closed = true;
        for ready in &self.queue.1 { ready.notify_all(); }
    }
    pub(super) fn join_native(&self) -> Result<(), String> {
        if self.workers.lock().unwrap().iter().any(|w|w.thread().id()==std::thread::current().id()) {
            return Err("native worker cannot join its own domain".into());
        }
        self.seal();
        if self.shutdown_failed.load(Ordering::Acquire) {return Err("native worker shutdown is unconfirmed".into());}
        let workers = std::mem::take(&mut *self.workers.lock().unwrap());
        let failed = workers.into_iter().fold(false, |failed, worker| worker.join().is_err() || failed);
        if failed {
            self.shutdown_failed.store(true, Ordering::Release);
            return Err("native worker shutdown is unconfirmed".into());
        }
        Ok(())
    }
    fn enqueue(&self, owner: Option<usize>, job: Job) -> PyResult<()> {
        let mut queue = self.queue.0.lock().unwrap();
        if queue.closed {
            return Err(PyRuntimeError::new_err("native SDK worker stopped"));
        }
        let serial=queue.serial;
        queue.serial=serial.checked_add(1).ok_or_else(||PyRuntimeError::new_err("native business submission sequence exhausted"))?;
        let wake=match owner {
            Some(index)=>{queue.pinned[index].push_back((serial,job));Some(index)},
            None=>{
                queue.shared.push_back((serial,job));
                queue.waiting.iter().position(|waiting|*waiting)
            },
        };
        if let Some(index)=wake {queue.waiting[index]=false;}
        drop(queue);
        if let Some(index)=wake {self.queue.1[index].notify_one();}

        Ok(())
    }
    fn submit_session_native(&self, assignment: &Arc<Mutex<Assignment>>, job: Job) -> Result<(), String> {
        // Always queue -> assignment lock order. Never run business or enter
        // Python while holding either lock.
        let mut queue = self.queue.0.lock().unwrap();
        if queue.closed { return Err("native SDK worker stopped".into()); }
        let serial = queue.serial;
        queue.serial = serial.checked_add(1).ok_or_else(||"native business submission sequence exhausted".to_owned())?;
        let mut state = assignment.lock().unwrap();
        let wake = if let Some(index) = state.owner {
            queue.pinned[index].push_back((serial, job));
            Some(index)
        } else if state.submitted {
            state.pending.push((serial, job));
            None
        } else {
            state.submitted = true;
            queue.shared.push_back((serial, Job::Bind(assignment.clone(), Box::new(job))));
            queue.waiting.iter().position(|waiting| *waiting)
        };
        if let Some(index) = wake { queue.waiting[index] = false; }
        drop(state);
        drop(queue);
        if let Some(index) = wake { self.queue.1[index].notify_one(); }
        Ok(())
    }
    fn submit_session(&self, assignment: &Arc<Mutex<Assignment>>, job: Job) -> PyResult<()> {
        self.submit_session_native(assignment, job).map_err(PyRuntimeError::new_err)
    }
    pub(super) fn submit_shared(&self, job: PythonJob) -> PyResult<()> {
        self.enqueue(None, Job::Python(job))
    }
}
static EXECUTOR: crate::process::ProcessOnce<Result<Executor, String>> = crate::process::ProcessOnce::new();
fn executor() -> PyResult<&'static Executor> {
    executor_native().map_err(PyRuntimeError::new_err)
}
fn executor_native() -> Result<&'static Executor, String> {
    EXECUTOR
        .get_or_init(Executor::new).map_err(str::to_owned)?
        .as_ref()
        .map_err(Clone::clone)
}
/// A stable business-thread assignment. Only Python invocation/conversion runs
/// here; callers await IO and acknowledgements after the returned native promise.
/// No Python Future or event-loop wakeup is needed for a native continuation.
#[derive(Clone, Copy, Debug)]
pub enum BusinessStage { Queued, Dequeued, GilRequested, GilAcquired, OwnerLoopEntered, PythonReturned }
pub type BusinessObserver = Arc<dyn Fn(BusinessStage) + Send + Sync>;
#[derive(Clone)]
pub struct PinnedWorker {
    assignment: Arc<Mutex<Assignment>>,
    observer: Option<BusinessObserver>,
    context: Arc<Mutex<Option<Arc<Py<PyAny>>>>>,
}
struct EnteredContext<'py> { py: Python<'py>, context: Arc<Py<PyAny>> }
impl Drop for EnteredContext<'_> {
    fn drop(&mut self) {
        if unsafe {pyo3::ffi::PyContext_Exit(self.context.as_ptr())} != 0 {
            PyErr::fetch(self.py).write_unraisable(self.py, None);
        }
    }
}
impl PinnedWorker {
    pub fn new() -> PyResult<Self> {
        executor()?;
        Ok(Self { assignment: Arc::new(Mutex::new(Assignment::default())), observer: None, context: Arc::new(Mutex::new(None)) })
    }
    pub fn observed(mut self, observer: BusinessObserver) -> Self {
        self.observer = Some(observer);
        self
    }
    fn record(&self, stage: BusinessStage) {
        if let Some(observer) = &self.observer {
            // Diagnostics have no authority to abandon an accepted operation.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer(stage)));
        }
    }
    fn invoke<T>(&self,py:Python<'_>,callback:impl FnOnce(Python<'_>)->PyResult<T>)->PyResult<T> {
        let existing=self.context.lock().unwrap().clone();
        let context=match existing {
            Some(context)=>context,
            None=>{
                let created=Arc::new(py.import("contextvars")?.getattr("Context")?.call0()?.unbind());
                *self.context.lock().unwrap()=Some(created.clone());created
            }
        };
        if unsafe {pyo3::ffi::PyContext_Enter(context.as_ptr())}!=0 {return Err(PyErr::fetch(py));}
        let entered=EnteredContext {py,context};
        let value=callback(py);drop(entered);value
    }
    /// Execute an actual Python step inside a native continuation on this
    /// worker. Context entry and GIL acquisition cover Python only, not ACK IO.
    pub fn with_python<T>(&self,callback:impl for<'py> FnOnce(Python<'py>)->PyResult<T>)->PyResult<T> {
        executor()?;
        if WORKER_DOMAIN.get()!=Arc::as_ptr(&executor()?.queue) as usize || WORKER_INDEX.get().is_none() || WORKER_INDEX.get()!=self.assignment.lock().unwrap().owner {return Err(PyRuntimeError::new_err("Python step is not on its pinned worker"));}
        self.record(BusinessStage::GilRequested);
        crate::bindings::python::with_python(|py| {
            self.record(BusinessStage::GilAcquired);
            let result = self.invoke(py,callback);
            self.record(BusinessStage::PythonReturned);
            result
        })
    }
    pub fn call<T, F>(&self, callback: F) -> PyResult<crate::promise::Promise<PyResult<T>>>
    where T: Send + 'static, F: for<'py> FnOnce(Python<'py>) -> PyResult<T> + Send + 'static {
        let (complete, result) = crate::promise::promise();
        let worker=self.clone();
        self.record(BusinessStage::Queued);
        executor()?.submit_session(&self.assignment, Job::Native(Box::new(move || {
            worker.record(BusinessStage::Dequeued);
            complete.resolve(worker.with_python(callback));
        })))?;
        Ok(result)
    }
}

/// Poll an owned continuation on its stable business worker. Pending native IO
/// releases the worker; wakes enqueue one poll, never one thread per operation.
struct PinnedTask<T: Send + 'static> {
    worker: PinnedWorker,
    queued: std::sync::atomic::AtomicBool,
    future: Mutex<Option<std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send>>>>,
    complete: Mutex<Option<crate::promise::Resolver<T>>>,
}
impl<T: Send + 'static> PinnedTask<T> {
    fn schedule_native(self: &Arc<Self>) -> Result<(), String> {
        let executor=match executor_native() {
            Ok(executor)=>executor,
            Err(error)=>{self.complete.lock().unwrap().take();return Err(error);},
        };
        if self.queued.swap(true, Ordering::AcqRel) { return Ok(()); }
        let task = self.clone();
        self.worker.record(BusinessStage::Queued);
        if let Err(error) = executor.submit_session_native(&self.worker.assignment, Job::Native(Box::new(move || {
            task.worker.record(BusinessStage::Dequeued);
            task.queued.store(false, Ordering::Release);
            let mut slot = task.future.lock().unwrap();
            let Some(future) = slot.as_mut() else { return; };
            let waker = std::task::Waker::from(task.clone());
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                future.as_mut().poll(&mut std::task::Context::from_waker(&waker))
            }));
            match outcome {
                Ok(std::task::Poll::Pending) => {},
                Ok(std::task::Poll::Ready(value)) => {
                    let retired = slot.take();
                    drop(slot);
                    drop(retired);
                    let complete = task.complete.lock().unwrap().take();
                    if let Some(complete) = complete { complete.resolve(value); }
                },
                Err(_) => {
                    let retired = slot.take();
                    drop(slot);
                    drop(retired);
                    task.complete.lock().unwrap().take();
                },
            }
        }))) {
            self.queued.store(false, Ordering::Release);
            self.complete.lock().unwrap().take();
            return Err(error);
        }
        Ok(())
    }
}
impl<T: Send + 'static> std::task::Wake for PinnedTask<T> {
    fn wake(self: Arc<Self>) { let _ = self.schedule_native(); }
    fn wake_by_ref(self: &Arc<Self>) { let _ = self.schedule_native(); }
}
impl PinnedWorker {
    pub fn run<T: Send + 'static>(&self, future: impl std::future::Future<Output = T> + Send + 'static)
        -> PyResult<crate::promise::Promise<T>> {
        self.run_native(future).map_err(PyRuntimeError::new_err)
    }
    fn run_native<T: Send + 'static>(&self, future: impl std::future::Future<Output = T> + Send + 'static)
        -> Result<crate::promise::Promise<T>, String> {
        let (complete, result) = crate::promise::promise();
        let task = Arc::new(PinnedTask { worker:self.clone(),
            queued:std::sync::atomic::AtomicBool::new(false),
            future:Mutex::new(Some(Box::pin(future))), complete:Mutex::new(Some(complete)) });
        task.schedule_native()?;
        Ok(result)
    }
}

/// Native-only jobs on the existing pinned SDK executor and Assignment. This
/// capability is compiled with `python`: workers attach to CPython once at
/// startup, but native polls execute in the existing `without_gil` job loop.
/// There is no second queue, executor or resource/instance registry here.
#[derive(Clone)]
pub struct NativeAffinity {
    pid: u32,
    worker: PinnedWorker,
}
impl NativeAffinity {
    /// Startup must initialize the existing workers while attachment is legal.
    /// Later instance construction only allocates an independent Assignment.
    pub fn initialize() -> Result<(), String> {
        executor_native().map(|_| ())
    }
    pub fn new() -> Result<Self, String> {
        Self::initialize()?;
        Ok(Self {
            pid: std::process::id(),
            worker: PinnedWorker {
                assignment: Arc::new(Mutex::new(Assignment::default())),
                observer: None,
                context: Arc::new(Mutex::new(None)),
            },
        })
    }
    pub fn run<T: Send + 'static>(
        &self,
        future: impl std::future::Future<Output = T> + Send + 'static,
    ) -> Result<crate::promise::Promise<T>, String> {
        if self.pid != std::process::id() {
            return Err("native affinity inherited across fork".into());
        }
        self.worker.run_native(future)
    }
    /// Check before accessing a thread-affine external handle, including close.
    pub fn check_current(&self) -> Result<(), String> {
        if self.pid != std::process::id() {
            return Err("native affinity inherited across fork".into());
        }
        let current = WORKER_INDEX.get();
        if current.is_none() || current != self.worker.assignment.lock().unwrap().owner {
            return Err("native operation is not on its original pinned worker".into());
        }
        Ok(())
    }
}

fn future(py: Python<'_>) -> PyResult<Py<PyAny>> {
    Ok(crate::bindings::future::new_future(py)?)
}
fn finish(py: Python<'_>, target: &Py<PyAny>, result: PyResult<Py<PyAny>>) {
    let target = target.bind(py);
    if target
        .call_method0("done")
        .and_then(|done| done.is_truthy())
        .unwrap_or(true)
    {
        return;
    }
    match result {
        Ok(value) => {
            let _ = target.call_method1("set_result", (value,));
        }
        Err(error) => {
            let _ = target.call_method1("set_exception", (error,));
        }
    }
}
#[pyclass(module = "omni_flow.utils.native_runtime")]
struct AwaitableCompletion {
    target: Mutex<Option<Py<PyAny>>>,
    propagate_cancellation: bool,
}
#[pymethods]
impl AwaitableCompletion {
    fn __call__(&self, py: Python<'_>, task: &Bound<'_, PyAny>) {
        let target = self.target.lock().unwrap().take();
        if let Some(target) = target {
            if self.propagate_cancellation
                && task
                    .call_method0("cancelled")
                    .and_then(|v| v.is_truthy())
                    .unwrap_or(false)
            {
                let _ = target.call_method0(py, "cancel");
            } else {
                finish(py, &target, task.call_method0("result").map(Bound::unbind));
            }
        }
    }
}
#[pyclass(module = "omni_flow.utils.native_runtime")]
struct AwaitableCancellation {
    task: Mutex<Option<Py<PyAny>>>,
}
#[pymethods]
impl AwaitableCancellation {
    fn __call__(&self, py: Python<'_>, target: &Bound<'_, PyAny>) -> PyResult<()> {
        let task = self.task.lock().unwrap().take();
        if target.call_method0("cancelled")?.is_truthy()? {
            if let Some(task) = &task {
                let task = task.bind(py);
                let event_loop = task.call_method0("get_loop")?;
                event_loop.call_method1("call_soon_threadsafe", (task.getattr("cancel")?,))?;
            }
        }
        drop(task);
        Ok(())
    }
}
fn start_awaitable(
    py: Python<'_>,
    coroutine: &Py<PyAny>,
    event_loop: &Py<PyAny>,
    target: &Py<PyAny>,
    propagate_cancellation: bool,
) -> PyResult<()> {
    if target.bind(py).call_method0("cancelled")?.is_truthy()? {
        coroutine.call_method0(py, "close")?;
        return Ok(());
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("loop", event_loop)?;
    let version = py.version_info();
    if version.major > 3 || version.minor >= 12 {
        kwargs.set_item("eager_start", true)?;
    }
    let task = py
        .import("asyncio")?
        .getattr("Task")?
        .call((coroutine,), Some(&kwargs))?;
    target.bind(py).call_method1(
        "add_done_callback",
        (Py::new(
            py,
            AwaitableCancellation {
                task: Mutex::new(Some(task.clone().unbind())),
            },
        )?,),
    )?;
    let completion = Py::new(
        py,
        AwaitableCompletion {
            target: Mutex::new(Some(target.clone_ref(py))),
            propagate_cancellation,
        },
    )?;
    if task.call_method0("done")?.is_truthy()? {
        completion.borrow(py).__call__(py, &task);
    } else {
        task.call_method1("add_done_callback", (completion,))?;
    }
    Ok(())
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct AwaitableDispatch {
    arguments: Mutex<Option<(Py<PyAny>, Py<PyAny>, Py<PyAny>)>>,
}
#[pymethods]
impl AwaitableDispatch {
    fn __call__(&self, py: Python<'_>) {
        let arguments = self.arguments.lock().unwrap().take();
        if let Some((coroutine, event_loop, target)) = arguments {
            if let Err(error) = start_awaitable(py, &coroutine, &event_loop, &target, true) {
                let _ = coroutine.call_method0(py, "close");
                finish(py, &target, Err(error));
            }
        }
    }
}
#[pyfunction]
fn sdk_awaitable(
    py: Python<'_>,
    coroutine: Py<PyAny>,
    event_loop: Py<PyAny>,
) -> PyResult<Py<PyAny>> {
    let target = future(py)?;
    let same_loop = py
        .import("asyncio")?
        .call_method0("get_running_loop")
        .is_ok_and(|current| current.is(event_loop.bind(py)));
    let result = if same_loop {
        start_awaitable(py, &coroutine, &event_loop, &target, false)
    } else {
        // Create and start the task in one owner-loop callback. An accepted
        // finalizer must enter its finally block before loop shutdown can cancel it.
        let dispatch = Py::new(
            py,
            AwaitableDispatch {
                arguments: Mutex::new(Some((
                    coroutine.clone_ref(py),
                    event_loop.clone_ref(py),
                    target.clone_ref(py),
                ))),
            },
        )?;
        event_loop
            .call_method1(py, "call_soon_threadsafe", (dispatch,))
            .map(|_| ())
    };
    if let Err(error) = result {
        let _ = coroutine.call_method0(py, "close");
        return Err(error);
    }
    Ok(target)
}
#[pyfunction]
fn sdk_call(
    py: Python<'_>,
    callback: Py<PyAny>,
    args: Py<PyTuple>,
    context: Py<PyAny>,
) -> PyResult<Py<PyAny>> {
    let target = future(py)?;
    let result = target.clone_ref(py);
    let executor = executor()?;
    executor.submit_shared(Box::new(move |py| {
        if !result
            .bind(py)
            .call_method0("set_running_or_notify_cancel")
            .and_then(|value| value.is_truthy())
            .unwrap_or(false)
        {
            return;
        }
        let value = (|| -> PyResult<Py<PyAny>> {
            let args = args.bind(py);
            let mut call = Vec::with_capacity(args.len() + 1);
            call.push(callback.clone_ref(py));
            call.extend(args.iter().map(Bound::unbind));
            Ok(context
                .bind(py)
                .call_method1("run", PyTuple::new(py, call)?)?
                .unbind())
        })();
        finish(py, &result, value);
    }))?;
    Ok(target)
}
/// A sequence of actual Python business hooks with stable worker and Context.
/// IO continuations never use this executor; they await their native futures.
#[pyclass(name="NativeBusinessSession",module="omni_flow.utils.native_runtime")]
#[derive(Clone)]
pub struct BusinessSession {pid:u32,worker:PinnedWorker,context:Arc<Py<PyAny>>}
impl BusinessSession {
    pub(crate) fn pid(&self)->u32 {self.pid}
    pub(crate) fn call_native<T,F>(&self,callback:F)->PyResult<crate::promise::Promise<PyResult<T>>>
    where T:Send+'static,F:for<'py> FnOnce(Python<'py>)->PyResult<T>+Send+'static {
        if self.pid!=std::process::id(){return Err(PyRuntimeError::new_err("business session inherited across fork"));}
        let context=self.context.clone();
        self.worker.call(move|py|{
            if unsafe{pyo3::ffi::PyContext_Enter(context.as_ptr())}!=0{return Err(PyErr::fetch(py));}
            let entered=EnteredContext{py,context};let result=callback(py);drop(entered);result
        })
    }
}
impl BusinessSession {
    fn call_body(&self,callback:Py<PyAny>,args:Py<PyTuple>)
        ->PyResult<std::pin::Pin<Box<dyn std::future::Future<Output=PyResult<Py<PyAny>>>+Send>>> {
        if self.pid!=std::process::id() {return Err(PyRuntimeError::new_err("business session inherited across fork"));}
        let worker=self.worker.clone();let context=self.context.clone();
        Ok(Box::pin(async move {
            worker.call(move |py| {
                let mut call=Vec::with_capacity(args.bind(py).len()+1);
                call.push(callback);call.extend(args.bind(py).iter().map(Bound::unbind));
                Ok(context.bind(py).call_method1("run",PyTuple::new(py,call)?)?.unbind())
            })?.await.ok_or_else(||PyRuntimeError::new_err("native business runtime stopped"))?
        }))
    }
}
#[pymethods]
impl BusinessSession {
    fn export_native_executor(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        if self.pid!=std::process::id(){return Err(PyRuntimeError::new_err("business session inherited across fork"));}
        crate::bindings::business_abi::export(py,self.clone())
    }

    #[new]
    pub(crate) fn new(py:Python<'_>)->PyResult<Self> {
        Ok(Self {pid:std::process::id(),worker:PinnedWorker::new()?,
            context:Arc::new(py.import("contextvars")?.call_method0("copy_context")?.unbind())})
    }
    fn call_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&crate::bindings::future::NativeCompletionPort,
        callback:Py<PyAny>,args:Py<PyTuple>)->PyResult<Py<PyAny>> {
        let body=self.call_body(callback,args)?;
        crate::bindings::future::bound_owned_future_to_python(py,event_loop,port,body,
            |value,_|Ok(value),|error|error,||Ok(()))
    }
    fn call_owned_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&crate::bindings::future::NativeCompletionPort,
        callback:Py<PyAny>,args:Py<PyTuple>)->PyResult<Py<PyAny>> {
        let body=self.call_body(callback,args)?;
        crate::bindings::future::bound_cancellable_owned_future_to_python(py,event_loop,port,body,
            |value,_|Ok(value),|error|error,||Ok(()),Arc::new(||{}))
    }
}
struct State {
    iterator: Option<Py<PyAny>>,
    context: Option<Py<PyAny>>,
    busy: bool,
    closing: bool,
    closed: bool,
    error: Option<PyErr>,
    closers: Vec<Py<PyAny>>,
}
struct Stream {
    pid: u32,
    worker: Arc<Mutex<Assignment>>,
    state: Mutex<State>,
}
impl Stream {
    fn complete_close(&self, py: Python<'_>) {
        let inputs = {
            let state = self.state.lock().unwrap();
            if state.closed {
                return;
            }
            (
                state.iterator.as_ref().unwrap().clone_ref(py),
                state.context.as_ref().unwrap().clone_ref(py),
            )
        };
        let error = (|| -> PyResult<()> {
            match inputs.0.bind(py).getattr("close") {
                Ok(close) if close.is_callable() => {
                    inputs.1.bind(py).call_method1("run", (close,))?;
                }
                Ok(_) => {}
                Err(error) if error.is_instance_of::<PyAttributeError>(py) => {}
                Err(error) => return Err(error),
            }
            Ok(())
        })()
        .err();
        let (closers, iterator, context) = {
            let mut state = self.state.lock().unwrap();
            state.busy = false;
            state.closing = true;
            state.closed = true;
            state.error = error.as_ref().map(|error| error.clone_ref(py));
            (
                std::mem::take(&mut state.closers),
                state.iterator.take(),
                state.context.take(),
            )
        };
        drop(iterator);
        drop(context);
        for target in closers {
            finish(
                py,
                &target,
                match &error {
                    Some(error) => Err(error.clone_ref(py)),
                    None => Ok(py.None()),
                },
            );
        }
    }
    fn close(self: &Arc<Self>, py: Python<'_>, target: Option<Py<PyAny>>) -> PyResult<()> {
        executor()?; // Reject inherited state before touching its mutex.
        let (schedule, immediate) = {
            let mut state = self.state.lock().unwrap();
            if state.closed {
                (
                    false,
                    target.map(|target| {
                        (
                            target,
                            state.error.as_ref().map(|error| error.clone_ref(py)),
                        )
                    }),
                )
            } else {
                if let Some(target) = target {
                    state.closers.push(target);
                }
                let schedule = !state.closing;
                state.closing = true;
                (schedule, None)
            }
        };
        if let Some((target, error)) = immediate {
            finish(
                py,
                &target,
                match error {
                    Some(error) => Err(error),
                    None => Ok(py.None()),
                },
            );
        }
        if schedule {
            let stream = self.clone();
            executor()?.submit_session(&self.worker, Job::Python(Box::new(move |py| stream.complete_close(py))))?;
        }
        Ok(())
    }
}
#[pyclass(name = "SDKStream", module = "omni_flow.utils.native_runtime")]
struct PythonSDKStream {
    stream: Arc<Stream>,
}
#[pymethods]
impl PythonSDKStream {
    fn next(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        executor()?;
        let target = future(py)?;
        {
            let mut state = self.stream.state.lock().unwrap();
            if state.closed || state.closing {
                drop(state);
                finish(
                    py,
                    &target,
                    Ok((true, py.None()).into_pyobject(py)?.unbind().into_any()),
                );
                return Ok(target);
            }
            if state.busy {
                return Err(PyRuntimeError::new_err("SDK iterator step already pending"));
            }
            state.busy = true;
        }
        let result = target.clone_ref(py);
        let stream = self.stream.clone();
        executor()?.submit_session(
            &self.stream.worker,
            Job::Python(Box::new(move |py| {
                if !result
                    .bind(py)
                    .call_method0("set_running_or_notify_cancel")
                    .and_then(|value| value.is_truthy())
                    .unwrap_or(false)
                {
                    stream.complete_close(py);
                    return;
                }
                let inputs = {
                    let state = stream.state.lock().unwrap();
                    (
                        state.iterator.as_ref().unwrap().clone_ref(py),
                        state.context.as_ref().unwrap().clone_ref(py),
                    )
                };
                let value = (|| -> PyResult<Py<PyAny>> {
                    Ok(inputs
                        .1
                        .bind(py)
                        .call_method1("run", (inputs.0.bind(py).getattr("__next__")?,))?
                        .unbind())
                })();
                match value {
                    Ok(value) => {
                        stream.state.lock().unwrap().busy = false;
                        finish(
                            py,
                            &result,
                            (false, value)
                                .into_pyobject(py)
                                .map(|value| value.unbind().into_any()),
                        );
                    }
                    Err(error) => {
                        let exhausted = error.is_instance_of::<PyStopIteration>(py);
                        stream.complete_close(py);
                        finish(
                            py,
                            &result,
                            if exhausted {
                                (true, py.None())
                                    .into_pyobject(py)
                                    .map(|value| value.unbind().into_any())
                            } else {
                                Err(error)
                            },
                        );
                    }
                }
            })),
        )?;
        Ok(target)
    }
    fn close(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let target = future(py)?;
        self.stream.close(py, Some(target.clone_ref(py)))?;
        Ok(target)
    }
}
impl Drop for PythonSDKStream {
    fn drop(&mut self) {
        if self.stream.pid != std::process::id() {
            // Parent business threads and Python iterator cleanup cannot be
            // resumed in this child. Retain inherited objects until process exit.
            std::mem::forget(self.stream.clone());
            return;
        }
        crate::bindings::python::with_python(|py| {
            let _ = self.stream.close(py, None);
        });
    }
}
#[pyfunction]
fn sdk_stream(iterator: Py<PyAny>, context: Py<PyAny>) -> PyResult<PythonSDKStream> {
    executor()?;
    let worker = Arc::new(Mutex::new(Assignment::default()));
    Ok(PythonSDKStream {
        stream: Arc::new(Stream {
            pid: std::process::id(),
            worker,
            state: Mutex::new(State {
                iterator: Some(iterator),
                context: Some(context),
                busy: false,
                closing: false,
                closed: false,
                error: None,
                closers: vec![],
            }),
        }),
    })
}
/// Drain and detach native Python thread states before CPython finalization.
/// Future completion alone does not mean its worker has left the interpreter.
fn check_business_shutdown(_py:Python<'_>)->PyResult<()> {
    if WORKER_INDEX.get().is_some() {
        Err(PyRuntimeError::new_err("native business worker cannot join its own domain"))
    } else {Ok(())}
}
pub(super) fn shutdown_business_workers(py: Python<'_>) -> PyResult<()> {
    check_business_shutdown(py)?;
    // Seal even an unused lazy domain. If construction is in progress, wait
    // without GIL for its original owner, then join that same owner below.
    let executor=py.without_gil(||EXECUTOR.get_or_init(||Err("native SDK worker stopped".into())))
        .map_err(PyRuntimeError::new_err)?;
    let Ok(executor)=executor else {return Ok(());};
    if executor.shutdown_failed.load(Ordering::Acquire) {
        return Err(PyRuntimeError::new_err("native Python business worker shutdown is unconfirmed"));
    }
    executor.queue.0.lock().unwrap().closed = true;
    for ready in &executor.queue.1 {ready.notify_all();}
    let workers = std::mem::take(&mut *executor.workers.lock().unwrap());
    py.without_gil(|| {
        let mut failed=false;
        for worker in workers {if worker.join().is_err() {failed=true;}}
        if failed {
            executor.shutdown_failed.store(true,Ordering::Release);
            Err(PyRuntimeError::new_err("native Python business worker panicked during shutdown"))
        } else {Ok(())}
    })
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    super::host_close::register(module,0,true,check_business_shutdown)?;
    super::host_close::register(module,4,false,shutdown_business_workers)?;
    module.add_class::<PythonSDKStream>()?;
    module.add_class::<BusinessSession>()?;
    #[cfg(unix)]
    super::queued_compute::register(module)?;
    module.add_function(wrap_pyfunction!(sdk_call, module)?)?;
    module.add_function(wrap_pyfunction!(sdk_stream, module)?)?;
    module.add_function(wrap_pyfunction!(sdk_awaitable, module)?)?;
    Ok(())
}

#[cfg(test)]
pub(super) static PINNED_TEST_SESSION:Mutex<()> = Mutex::new(());

#[cfg(test)]
mod pinned_tests {
    use super::*;
    // These tests share process-global business workers and one interpreter.
    // A test deliberately holding GIL while waiting for a native poll must not
    // strand another test's Python job ahead of that poll on the same worker.
    use super::PINNED_TEST_SESSION as TEST_SESSION;
    #[test]
    fn native_affinity_keeps_thread_and_completes_success_and_error_with_gil_held() {
        let _session = TEST_SESSION.lock().unwrap();
        pyo3::prepare_freethreaded_python();
        let affinity = NativeAffinity::new().unwrap();
        assert!(affinity.check_current().is_err());
        let current = affinity.clone();
        let original = affinity.run(async move {
            current.check_current().unwrap();
            std::thread::current().id()
        }).unwrap().blocking_wait().unwrap();
        crate::bindings::python::with_python(|_py| {
            // Keep the GIL throughout, including the error path. This uses the
            // exact same Job::Native / PinnedTask as provider operations.
            for fail in [false, true] {
                let (sent, received) = std::sync::mpsc::channel();
                let current = affinity.clone();
                affinity.run(async move {
                    current.check_current().unwrap();
                    assert_eq!(std::thread::current().id(), original);
                    assert_eq!(unsafe { pyo3::ffi::PyGILState_Check() }, 0);
                    let result: Result<usize, String> = if fail { Err("original native error".into()) } else { Ok(37) };
                    sent.send(result).unwrap();
                }).unwrap();
                let result = received.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
                assert_eq!(result.is_err(), fail);
            }
        });
    }
    #[test]
    fn native_affinity_dropped_observer_keeps_pending_job_and_original_thread_drop() {
        let _session = TEST_SESSION.lock().unwrap();
        pyo3::prepare_freethreaded_python();
        let affinity = NativeAffinity::new().unwrap();
        let (release, pending) = crate::promise::promise();
        let (entered, started) = std::sync::mpsc::channel();
        let (destroyed, dropped) = std::sync::mpsc::channel();
        struct OriginalDrop(std::thread::ThreadId, std::sync::mpsc::Sender<()>);
        impl Drop for OriginalDrop {
            fn drop(&mut self) {
                assert_eq!(self.0, std::thread::current().id());
                self.1.send(()).unwrap();
            }
        }
        let current = affinity.clone();
        let observer = affinity.run(async move {
            current.check_current().unwrap();
            let original = std::thread::current().id();
            let guard = OriginalDrop(original, destroyed);
            entered.send(original).unwrap();
            assert_eq!(pending.await, Some(()));
            current.check_current().unwrap();
            drop(guard);
        }).unwrap();
        let original = started.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        drop(observer);
        assert!(dropped.try_recv().is_err());
        // A pending continuation releases its assigned worker rather than
        // holding it blocked; another native job still uses that exact worker.
        let current = affinity.clone();
        assert_eq!(affinity.run(async move {
            current.check_current().unwrap();
            std::thread::current().id()
        }).unwrap().blocking_wait(), Some(original));
        release.resolve(());
        dropped.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
    }
    #[test]
    fn native_continuation_does_not_acquire_gil_and_python_steps_restore_context() {
        let _session = TEST_SESSION.lock().unwrap();
        pyo3::prepare_freethreaded_python();
        let worker=PinnedWorker::new().unwrap();
        let variable=worker.call(|py| {
            let variable=py.import("contextvars")?.getattr("ContextVar")?.call1(("continuation",))?;
            variable.call_method1("set",(29,))?;Ok(variable.unbind())
        }).unwrap().blocking_wait().unwrap().unwrap();
        let (sent,received)=std::sync::mpsc::channel();
        crate::bindings::python::with_python(|_py| {
            // Deliberately retain the GIL while awaiting a native-only poll.
            // The old poll wrapper could not make progress until we released it.
            worker.run(async move {sent.send(()).unwrap();}).unwrap();
            received.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        });
        let python_worker=worker.clone();
        let observed=worker.run(async move {
            python_worker.with_python(|py|variable.call_method0(py,"get")?.extract::<u32>(py))
        }).unwrap().blocking_wait().unwrap().unwrap();
        assert_eq!(observed,29);
    }
    #[test]
    fn observer_separates_queue_and_interpreter_entry_without_owning_completion() {
        let _session = TEST_SESSION.lock().unwrap();
        pyo3::prepare_freethreaded_python();
        let stages = Arc::new(Mutex::new(Vec::new()));
        let observed = stages.clone();
        let worker = PinnedWorker::new().unwrap().observed(Arc::new(move |stage| {
            observed.lock().unwrap().push((stage, unsafe {pyo3::ffi::PyGILState_Check()} != 0));
        }));
        assert_eq!(worker.call(|_|Ok(17)).unwrap().blocking_wait().unwrap().unwrap(),17);
        let stages=stages.lock().unwrap();
        assert!(matches!(stages[0].0,BusinessStage::Queued));
        assert!(matches!(stages[1],(BusinessStage::Dequeued,false)));
        assert!(matches!(stages[2],(BusinessStage::GilRequested,false)));
        assert!(matches!(stages[3],(BusinessStage::GilAcquired,true)));
        assert!(matches!(stages[4],(BusinessStage::PythonReturned,true)));
        drop(stages);
        let worker=worker.observed(Arc::new(|_|panic!("diagnostic observer failed")));
        assert_eq!(worker.call(|_|Ok(23)).unwrap().blocking_wait().unwrap().unwrap(),23);
    }
    #[test]
    fn pinned_continuation_releases_worker_while_ack_is_pending() {
        let _session = TEST_SESSION.lock().unwrap();
        pyo3::prepare_freethreaded_python();
        let worker = PinnedWorker::new().unwrap();
        let (ack, pending) = crate::promise::promise::<()>();
        let (started, entered) = std::sync::mpsc::channel();
        let completed = worker.run(async move {
            let thread = std::thread::current().id();
            started.send(thread).unwrap();
            pending.await.unwrap();
            assert_eq!(thread, std::thread::current().id());
            73
        }).unwrap();
        let thread = entered.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        let other = worker.call(move |_| {
            assert_eq!(thread, std::thread::current().id());
            Ok(17)
        }).unwrap().blocking_wait().unwrap().unwrap();
        assert_eq!(other, 17);
        assert!(!completed.is_ready());
        ack.resolve(());
        assert_eq!(completed.blocking_wait(), Some(73));
        let panicked = worker.run(async { panic!("continuation panic"); }).unwrap();
        assert!(panicked.blocking_wait().is_none());
        assert_eq!(worker.run(async { 19 }).unwrap().blocking_wait(), Some(19));
    }
    #[test]
    fn pinned_steps_share_thread_but_isolate_context_and_release_between_steps() {
        let _session = TEST_SESSION.lock().unwrap();
        pyo3::prepare_freethreaded_python();
        let variable = crate::bindings::python::with_python(|py| {
            py.import("contextvars").unwrap().getattr("ContextVar").unwrap()
                .call1(("pinned-request",)).unwrap().unbind()
        });
        let variable = Arc::new(variable);
        let first = PinnedWorker::new().unwrap();
        let second = PinnedWorker { assignment:first.assignment.clone(), observer: None, context:Arc::new(Mutex::new(None)) };
        let value = variable.clone();
        let thread = first.call(move |py| {
            value.call_method1(py,"set",("first",))?;
            Ok(std::thread::current().id())
        }).unwrap().blocking_wait().unwrap().unwrap();
        // A first stream's ACK can remain pending while another stream uses
        // this exact worker. Neither request borrows the other's Context.
        let (_ack, pending_ack) = crate::promise::promise::<()>();
        let value = variable.clone();
        let observed = second.call(move |py| {
            assert_eq!(std::thread::current().id(),thread);
            let prior = value.call_method1(py,"get",("unset",))?.extract::<String>(py)?;
            value.call_method1(py,"set",("second",))?;
            Ok(prior)
        }).unwrap().blocking_wait().unwrap().unwrap();
        assert_eq!(observed,"unset");assert!(!pending_ack.is_ready());
        assert_eq!(first.call(move |py| {
            assert_eq!(std::thread::current().id(),thread);
            variable.call_method0(py,"get")?.extract::<String>(py)
        }).unwrap().blocking_wait().unwrap().unwrap(),"first");
        assert!(first.call::<(),_>(|_|panic!("opaque business panic"))
            .unwrap().blocking_wait().is_none());
        assert_eq!(first.call(|_|Ok(7)).unwrap().blocking_wait().unwrap().unwrap(),7);
    }
}

#[cfg(test)]
mod ready_queue_tests {
    use super::*;
    #[test]
    fn first_available_worker_claims_session_and_preserves_pending_submission_order() {
        let executor = Executor {
            queue: Arc::new((Mutex::new(Jobs {pinned:(0..4).map(|_|Default::default()).collect(), shared:Default::default(), serial:0,
                waiting:vec![false;4], closed:false}), (0..4).map(|_|Condvar::new()).collect())),
            workers: Mutex::new(vec![]),
            shutdown_failed: AtomicBool::new(false),
        };
        let assignment = Arc::new(Mutex::new(Assignment::default()));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let job = |n| { let seen=seen.clone(); Job::Native(Box::new(move ||seen.lock().unwrap().push(n))) };
        executor.submit_session(&assignment, job(0)).unwrap();
        executor.enqueue(Some(2), job(1)).unwrap();
        executor.submit_session(&assignment, job(2)).unwrap();
        assert_eq!(assignment.lock().unwrap().owner, None);
        // Worker 2 is available first, irrespective of creation order. Pending
        // session work merges with its existing work in submission order.
        for expected in 0..3 {
            let next=executor.queue.0.lock().unwrap().take(2).unwrap();
            match next {Job::Native(run)=>run(), _=>panic!("expected native job")};
            assert_eq!(seen.lock().unwrap().last(), Some(&expected));
        }
        assert_eq!(assignment.lock().unwrap().owner, Some(2));
        executor.submit_session(&assignment, job(3)).unwrap();
        assert!(executor.queue.0.lock().unwrap().take(0).is_none());
        match executor.queue.0.lock().unwrap().take(2).unwrap() {Job::Native(run)=>run(), _=>unreachable!()};
        assert_eq!(*seen.lock().unwrap(),vec![0,1,2,3]);
        executor.queue.0.lock().unwrap().closed=true;
        assert!(executor.submit_session(&assignment,job(4)).is_err());
    }
    #[test]
    fn per_worker_queue_preserves_shared_and_pinned_eligible_fifo() {
        let observed=Arc::new(Mutex::new(Vec::new()));
        let mut jobs=Jobs {pinned:(0..4).map(|_|Default::default()).collect(),shared:Default::default(),serial:0,waiting:vec![false;4],closed:false};
        for (serial,owner) in [(0,Some(1)),(1,None),(2,Some(0)),(3,Some(1)),(4,None)] {
            let observed=observed.clone();
            let job=Job::Native(Box::new(move ||observed.lock().unwrap().push(serial)));
            match owner {Some(index)=>jobs.pinned[index].push_back((serial,job)),None=>jobs.shared.push_back((serial,job))};
        }
        for worker in [0,1,0,1,0] {
            match jobs.take(worker).unwrap() {Job::Native(run)=>run(),Job::Python(_)|Job::Bind(..)=>unreachable!()};
        }
        assert_eq!(*observed.lock().unwrap(),vec![1,0,2,3,4]);
        assert!(jobs.take(0).is_none());
        assert!(jobs.take(1).is_none());
    }
}
