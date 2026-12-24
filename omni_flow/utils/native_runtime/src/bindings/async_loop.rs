//! A Python coroutine owner for synchronous compute hosts. IO still uses the
//! existing Rust Futures/CompletionPort; this thread only advances Python
//! continuations, independently of a host's long compute iteration.
use crate::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::{PyRuntimeError, PyTimeoutError}, prelude::*};
use std::sync::{Arc, Condvar, Mutex, atomic::{AtomicBool, Ordering}};
use std::thread::JoinHandle;

struct RetainedCall {
    native_projection: bool,
    payload: Py<PyAny>, preparation: Option<Py<NativeLoopCall>>,
    cleanup: Option<Py<NativeLoopCall>>, claimed: bool, cleaning: bool,
    cleanup_waiters: Vec<crate::promise::Resolver<Result<Py<NativeLoopCall>, String>>>,
}

// closed, Python operations, generation, unconsumed native-ready, native observers
type ProgressState=(bool,usize,u64,usize,usize);

struct Owner {
    pid: u32,
    event_loop: Py<PyAny>,
    external_loop: bool,
    external_thread: Mutex<Option<std::thread::ThreadId>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    close_busy: AtomicBool,
    admission_sealed: AtomicBool,
    close_complete: AtomicBool,
    state: Mutex<ProgressState>,
    progress: Condvar,
    retained: Mutex<std::collections::BTreeMap<String, RetainedCall>>,
}
// Startup registration only. Runtime host checks remain native and never
// acquire the GIL to discover an external loop's execution thread.
#[pyclass]
struct ExternalThread { owner:Arc<Owner> }
#[pymethods]
impl ExternalThread {fn __call__(&self){*self.owner.external_thread.lock().unwrap()=Some(std::thread::current().id());}}
#[derive(Default)]
struct Owners {closed:bool,starting:usize,owners:Vec<Arc<Owner>>}
#[derive(Default)]
struct OwnerRegistry {state:Mutex<Owners>,progress:Condvar}
static OWNERS: crate::process::ProcessOnce<OwnerRegistry> = crate::process::ProcessOnce::new();
thread_local! {static ON_INTERNAL_LOOP:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};}
struct OwnerStart {registry:&'static OwnerRegistry,active:bool}
impl OwnerStart {
    fn begin()->PyResult<Self> {
        let registry=OWNERS.get_or_init(Default::default).map_err(PyRuntimeError::new_err)?;
        let mut state=registry.state.lock().unwrap();
        if state.closed {return Err(PyRuntimeError::new_err("native async loop registration is closed"));}
        state.starting=state.starting.checked_add(1).ok_or_else(||PyRuntimeError::new_err("native async loop registration overflow"))?;
        Ok(Self {registry,active:true})
    }
    fn finish(mut self,owner:&Arc<Owner>) {
        {let mut state=self.registry.state.lock().unwrap();
            state.owners.push(owner.clone());state.starting-=1;self.active=false;}
        self.registry.progress.notify_all();
    }
}
impl Drop for OwnerStart {fn drop(&mut self) {
    if self.active {
        {let mut state=self.registry.state.lock().unwrap();state.starting-=1;}
        self.registry.progress.notify_all();
    }
}}

struct CloseAttempt<'a>(&'a AtomicBool);
impl Drop for CloseAttempt<'_> {
    fn drop(&mut self) { self.0.store(false, Ordering::Release); }
}

impl Owner {
    fn on_owner_thread(&self) -> bool {
        if self.external_loop {
            return self.external_thread.lock().unwrap().is_some_and(|id|id==std::thread::current().id());
        }
        self.thread.lock().unwrap().as_ref().is_some_and(|thread|
            thread.thread().id() == std::thread::current().id())
    }

    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err("async loop inherited across fork"));
        }
        Ok(())
    }
    fn wait_locked(&self,state:std::sync::MutexGuard<'_,ProgressState>,timeout:std::time::Duration) {
        let generation=state.2;
        let _=self.progress.wait_timeout_while(state,timeout,
            |state|!state.0 && state.3==0 && state.2==generation).unwrap();
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.check()?;
        if !self.external_loop && self.thread.lock().unwrap().as_ref().is_some_and(|thread|
            thread.thread().id() == std::thread::current().id()) {
            return Err(PyRuntimeError::new_err("async loop cannot join its own thread"));
        }
        // Admission closure is not a physical join receipt. Concurrent callers
        // must not report success while the first caller is still joining.
        if self.close_busy.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return Err(PyTimeoutError::new_err("async loop close is still unconfirmed"));
        }
        let _attempt = CloseAttempt(&self.close_busy);
        if self.close_complete.load(Ordering::Acquire) { return Ok(()); }
        {
            let mut state = self.state.lock().unwrap();
            if !self.retained.lock().unwrap().is_empty() {
                return Err(PyRuntimeError::new_err("async loop has undrained retained calls"));
            }
            if state.1 != 0 || state.4 != 0 { return Err(PyRuntimeError::new_err("async loop has undrained operations or native observations")); }
            state.0 = true;
        }
        if self.external_loop {
            // The caller owns this business loop. Closing this original host
            // seals its own admission under the same active-count lock above;
            // it never stops or joins the external loop.
            self.close_complete.store(true,Ordering::Release);
            return Ok(());
        }
        let finished = self.thread.lock().unwrap().as_ref()
            .map(|thread| thread.is_finished())
            .ok_or_else(|| PyTimeoutError::new_err("async loop join result is unconfirmed"))?;
        if !finished {
            let event_loop = self.event_loop.bind(py);
            // On notification failure leave the original handle available for
            // a retry; state.0 alone can never make a later close succeed.
            event_loop.call_method1("call_soon_threadsafe", (event_loop.getattr("stop")?,))?;
        }
        let thread = self.thread.lock().unwrap().take()
            .ok_or_else(|| PyTimeoutError::new_err("async loop join handle is unconfirmed"))?;
        py.without_gil(|| thread.join())
            .map_err(|_| PyTimeoutError::new_err("async loop thread panicked; shutdown unconfirmed"))?;
        self.close_complete.store(true, Ordering::Release);
        Ok(())
    }
}

/// Same-extension native observation of the original compute host's progress.
/// This owns notification delivery only, never IO completion or cancellation.
/// It is a Rust helper, not a cross-cdylib ABI or an additional executor.
#[derive(Clone)]
pub struct NativeProgress { owner:Arc<Owner> }
#[derive(Clone,Copy,PartialEq,Eq)]
enum ObservationPhase { Pending, Ready, Observed }
struct ObservationInner { owner:Arc<Owner>, phase:Mutex<ObservationPhase> }
#[derive(Clone)]
pub struct NativeObservation { inner:Arc<ObservationInner> }
impl NativeProgress {
    /// Close the same shared loop after domain owners have physically drained.
    pub fn close_drained(&self, py: Python<'_>) -> PyResult<()> { self.owner.close(py) }

    /// Same existing scheduler idle observation, with no Python method call or
    /// new timer/queue. This is not an MM IO/completion wait. The original bound
    /// keeps scheduler socket/abort intake responsive between compute turns.
    pub fn wait_existing_scheduler_progress(&self, py: Python<'_>, timeout_ms:u64) -> PyResult<()> {
        self.owner.check()?;
        let _host=self.checked_compute_host()?;
        if timeout_ms>1000 {return Err(PyRuntimeError::new_err("progress wait exceeds 1000 ms"));}
        py.without_gil(|| {
            let state=self.owner.state.lock().unwrap();
            self.owner.wait_locked(state,std::time::Duration::from_millis(timeout_ms));
        });
        Ok(())
    }
    /// Bounded compute-host wait until `ready()` becomes true, the progress
    /// owner closes, or `timeout` elapses. Reuses the existing `owner.progress`
    /// condvar without polling timers or holding the GIL.
    pub fn wait_until_progress_or_timeout<F>(
        &self,
        py: Python<'_>,
        timeout: std::time::Duration,
        mut ready: F,
    ) -> PyResult<bool>
    where
        F: FnMut() -> bool + Send,
    {
        self.owner.check()?;
        let _host = self.checked_compute_host()?;
        if timeout.is_zero() || ready() {
            return Ok(true);
        }
        let deadline = std::time::Instant::now() + timeout;
        Ok(py.without_gil(|| {
            loop {
                let state = self.owner.state.lock().unwrap();
                if state.0 {
                    return false;
                }
                let generation = state.2;
                drop(state);
                if ready() {
                    return true;
                }
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    return ready();
                }
                let state = self.owner.state.lock().unwrap();
                if state.0 {
                    return false;
                }
                if state.2 != generation {
                    continue;
                }
                let _ = self.owner.progress.wait_timeout_while(
                    state,
                    remaining,
                    |state| !state.0 && state.2 == generation,
                ).unwrap();
            }
        }))
    }
    /// Identity only, for a batch borrowing several requests from the SAME
    /// existing notification owner. No lock, registration or resource claim.
    pub fn same_owner(&self,other:&Self)->bool {
        self.owner.pid==std::process::id() && other.owner.pid==std::process::id()
            && Arc::ptr_eq(&self.owner,&other.owner)
    }
    /// Same-extension proof for the actual synchronous numerical thread. PID
    /// is checked before any inherited owner mutex; no Python callback runs.
    /// Reserve the original observation separately, before submit_owned.
    pub fn checked_compute_host(&self)->PyResult<crate::task::ComputeHostToken> {
        if self.owner.pid!=std::process::id() {
            return Err(PyRuntimeError::new_err("native progress inherited across fork"));
        }
        if self.owner.on_owner_thread() {
            return Err(PyRuntimeError::new_err("async owner loop cannot block on compute IO completion"));
        }
        crate::task::checked_compute_host().map_err(PyRuntimeError::new_err)
    }
    pub fn observe(&self)->Result<NativeObservation,String> {
        if self.owner.pid!=std::process::id() {return Err("native progress inherited across fork".into());}
        let mut state=self.owner.state.lock().unwrap();
        if state.0 || self.owner.admission_sealed.load(Ordering::Acquire) {return Err("async loop is closed".into());}
        state.4=state.4.checked_add(1).ok_or("native observation count overflow")?;
        drop(state);
        Ok(NativeObservation {inner:Arc::new(ObservationInner {owner:self.owner.clone(),phase:Mutex::new(ObservationPhase::Pending)})})
    }
}
impl NativeObservation {
    /// Signal only after the real completion payload has been retained/queued.
    /// Ready stays sticky until the compute host consumes that observation.
    pub fn signal(&self)->Result<(),String> {
        if self.inner.owner.pid!=std::process::id() {return Err("native observation inherited across fork".into());}
        let mut phase=self.inner.phase.lock().unwrap();
        if *phase!=ObservationPhase::Pending {return Ok(());}
        let mut state=self.inner.owner.state.lock().unwrap();
        state.3+=1;state.2=state.2.wrapping_add(1);*phase=ObservationPhase::Ready;
        drop(state);drop(phase);
        self.inner.owner.progress.notify_all();Ok(())
    }
    /// Consuming/detaching delivery cannot complete, cancel or release its IO.
    pub fn observed(&self) {self.inner.observed();}
}
impl ObservationInner {
    fn observed(&self) {
        if self.owner.pid!=std::process::id() {return;}
        let mut phase=self.phase.lock().unwrap();
        if *phase==ObservationPhase::Observed {return;}
        let mut state=self.owner.state.lock().unwrap();
        if *phase==ObservationPhase::Ready {state.3-=1;}
        state.4-=1;state.2=state.2.wrapping_add(1);*phase=ObservationPhase::Observed;
        drop(state);drop(phase);self.owner.progress.notify_all();
    }
}
impl Drop for ObservationInner {fn drop(&mut self) {self.observed();}}
/// Startup binding to the exact NativeAsyncLoop type in this extension.
/// Other extensions must use their versioned service ABI, not this Rust type.
pub fn native_progress(value:&Bound<'_,PyAny>)->PyResult<NativeProgress> {
    let native=value.extract::<PyRef<'_,NativeAsyncLoop>>()?;
    native.owner.check()?;Ok(NativeProgress {owner:native.owner.clone()})
}

/// Explicit Python projection root in the original loop's retained table.
/// This token is private Rust plumbing, not an MM authority or a Python API.
/// Dropping it does not remove an accepted payload. Only the domain's proven
/// retirement calls release_after_drain; Unknown remains named/fail-closed.
pub struct NativeRetainedProjection {
    owner: Arc<Owner>,
    key: String,
    payload: usize,
}
impl NativeRetainedProjection {
    pub fn release_after_drain(self) -> PyResult<()> {
        self.release_after_drain_owned().map_err(PyRuntimeError::new_err)
    }

    /// Called only after the original domain owner confirmed physical drain
    /// and its transport/TP retirement. Removing this projection is not itself
    /// a completion proof. Unknown keeps the original retained root mounted.
    pub fn release_after_drain_owned(self) -> Result<(), String> {
        // Reject forked handles before touching an inherited mutex.
        if self.owner.pid != std::process::id() {
            return Err("async loop inherited across fork".into());
        }
        let removed = {
            let mut retained = self.owner.retained.lock().unwrap();
            let entry = retained
                .get(&self.key)
                .ok_or_else(|| "native retained projection absent".to_owned())?;
            if !entry.native_projection || entry.payload.as_ptr() as usize != self.payload {
                return Err("native retained projection identity changed".into());
            }
            retained.remove(&self.key)
        };
        drop(removed); // Python finalizers may reenter: never under native locks.
        Ok(())
    }
}
impl NativeProgress {
    /// Register an accepted domain projection using the existing table and
    /// close serialization. No coroutine, executor or extra owner map.
    pub fn retain_projection(&self, payload: Py<PyAny>) -> PyResult<NativeRetainedProjection> {
        self.owner.check()?;
        static NEXT: Mutex<u64> = Mutex::new(1);
        let id = {
            let mut next = NEXT.lock().unwrap();
            let id = *next;
            *next = next
                .checked_add(1)
                .ok_or_else(|| PyRuntimeError::new_err("native retained identity exhausted"))?;
            id
        };
        let key = format!("native-projection:{id}");
        let pointer = payload.as_ptr() as usize;
        let admitted = {
            let state = self.owner.state.lock().unwrap();
            if state.0 || self.owner.admission_sealed.load(Ordering::Acquire) {
                false
            } else {
                let mut retained = self.owner.retained.lock().unwrap();
                if retained.contains_key(&key) {
                    return Err(PyRuntimeError::new_err(
                        "native retained identity already registered",
                    ));
                }
                retained.insert(
                    key.clone(),
                    RetainedCall {
                        native_projection: true,
                        payload,
                        preparation: None,
                        cleanup: None,
                        claimed: false,
                        cleaning: false,
                        cleanup_waiters: Vec::new(),
                    },
                );
                true
            }
        };
        if !admitted {
            return Err(PyRuntimeError::new_err("async loop is closed"));
        }
        Ok(NativeRetainedProjection {
            owner: self.owner.clone(),
            key,
            payload: pointer,
        })
    }
}

/// Rust observation of a business callback on the existing loop. Dropping
/// this receipt never cancels the callback or substitutes for its IO fence.
/// Same-extension helper only; this is not a cross-cdylib Rust ABI.
pub struct NativeBusinessReceipt {
    call: NativeLoopCall,
}
/// `Completed` is the actual callback result after its physical return fence.
/// `Unconfirmed` means the original owner/completion transport was lost; it
/// must never authorize input release merely because a public future failed.
pub enum BusinessJoinFailure {
    Completed(PyErr),
    Unconfirmed(PyErr),
}
impl NativeBusinessReceipt {
    pub async fn join(self) -> PyResult<Py<PyAny>> {
        self.join_classified().await.map_err(|error|match error {
            BusinessJoinFailure::Completed(error)|BusinessJoinFailure::Unconfirmed(error)=>error,
        })
    }
    pub async fn join_classified(&self) -> Result<Py<PyAny>,BusinessJoinFailure> {
        let (resolver, waiter) = crate::promise::promise();
        let queued = {
            let mut pending = self.call.completion.lock().unwrap();
            if let Some(pending) = pending.as_mut() {pending.push(resolver);true} else {false}
        };
        if queued && waiter.await.is_none() {
            return Err(BusinessJoinFailure::Unconfirmed(PyRuntimeError::new_err("async business completion was lost")));
        }
        self.call.owner.check().map_err(BusinessJoinFailure::Unconfirmed)?;
        crate::bindings::python::with_python(|py| self.call.future.call_method0(py, "result"))
            .map_err(BusinessJoinFailure::Completed)
    }
}

impl NativeProgress {
    /// Submit an explicitly adapted business coroutine after its caller has
    /// reserved the original protocol entry. Parameter/CUDA-context adapters
    /// create the coroutine; only this shared loop owns its execution.
    pub fn submit_business_coroutine(&self,py:Python<'_>,coroutine:Py<PyAny>)->PyResult<Py<PyAny>> {
        self.owner.check()?;
        Py::new(py,NativeAsyncLoop {owner:self.owner.clone()}.submit(py,coroutine)?).map(Py::into_any)
    }
    /// Retain an already accepted business callback on this exact owner.
    /// No duck-typed Future, cancellation handle, or second task is introduced.
    /// Numerical-context adapters may submit through the Python SDK once; all
    /// subsequent completion agreement and transport belongs to native callers.
    pub fn retain_business(&self,py:Python<'_>,value:&Bound<'_,PyAny>)->PyResult<NativeBusinessReceipt> {
        self.owner.check()?;
        let call=value.extract::<PyRef<'_,NativeLoopCall>>()?;
        call.owner.check()?;
        if !Arc::ptr_eq(&self.owner,&call.owner) {
            return Err(PyRuntimeError::new_err("business receipt belongs to another native loop"));
        }
        Ok(NativeBusinessReceipt {call:NativeLoopCall {pid:call.pid,
            future:call.future.clone_ref(py),ready:call.ready.clone(),
            owner:call.owner.clone(),completion:call.completion.clone()}})
    }
    /// Only declared asynchronous business overrides use this boundary.
    /// Framework MM operations must await their Rust Future directly.
    pub fn submit_business(
        &self,
        py: Python<'_>,
        callback: &Py<PyAny>,
        args: &Bound<'_, pyo3::types::PyTuple>,
    ) -> PyResult<NativeBusinessReceipt> {
        self.owner.check()?;
        if self.owner.state.lock().unwrap().0 || self.owner.admission_sealed.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err("async loop is closed"));
        }
        let coroutine = callback.call1(py, args)?;
        let call = NativeAsyncLoop {
            owner: self.owner.clone(),
        }
        .submit(py, coroutine)?;
        Ok(NativeBusinessReceipt { call })
    }
}

// Fan out the original callback completion through the shared loop-neutral
// Promise, so Python-only extensions need no native IO runtime feature.
type Completion = Mutex<Option<Vec<crate::promise::Resolver<()>>>>;

#[pyclass]
struct Completed { owner: Arc<Owner>, ready: Arc<AtomicBool>, completion: Arc<Completion> }
#[pymethods]
impl Completed {
    fn __call__(&self, _future: &Bound<'_, PyAny>) {
        let mut state = self.owner.state.lock().unwrap();
        state.1 -= 1;
        state.2 = state.2.wrapping_add(1);
        self.ready.store(true, Ordering::Release);
        drop(state);
        self.owner.progress.notify_all();
        let waiters = self.completion.lock().unwrap().take().unwrap_or_default();
        // Waking a task can reenter; never resolve under either owner lock.
        for waiter in waiters { waiter.resolve(()); }
    }
}

/// Read-only completion receipt: observer cancellation must never discard the
/// physical coroutine. Domain cancellation belongs to the request owner.
#[pyclass(module="omni_flow.utils.native_runtime")]
struct NativeLoopCall { pid: u32, future: Py<PyAny>, ready: Arc<AtomicBool>, owner: Arc<Owner>, completion: Arc<Completion> }
#[pymethods]
impl NativeLoopCall {
    fn done(&self, py: Python<'_>) -> PyResult<bool> {
        if self.pid != std::process::id() {return Err(PyRuntimeError::new_err("loop call inherited across fork"));}
        let _ = py;
        Ok(self.ready.load(Ordering::Acquire))
    }
    /// Join the exact physical operation from a synchronous compute host.
    /// This never occupies the coroutine owner or holds the GIL while waiting.
    fn wait(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.owner.check()?;
        if self.owner.on_owner_thread() {
            return Err(PyRuntimeError::new_err("async loop cannot wait on its own thread"));
        }
        py.without_gil(|| {
            let state = self.owner.state.lock().unwrap();
            let _guard = self.owner.progress.wait_while(state,
                |_| !self.ready.load(Ordering::Acquire)).unwrap();
        });
        self.result(py)
    }
    /// Await the original callback from any event loop, including its own.
    /// Observer cancellation affects delivery only; the original callback stays
    /// owned. Domain cleanup must still join it and its actual resource fence.
    fn wait_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &crate::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        self.owner.check()?;
        let receipt=NativeBusinessReceipt {call:NativeLoopCall {pid:self.pid,
            future:self.future.clone_ref(py),ready:self.ready.clone(),owner:self.owner.clone(),completion:self.completion.clone()}};
        crate::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            receipt.join(),|value,_py|Ok(value),|error:PyErr|error,||Ok(()))
    }
    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if !self.done(py)? {return Err(PyRuntimeError::new_err("loop call is not complete"));}
        self.future.call_method0(py, "result")
    }
}

#[pyclass(module="omni_flow.utils.native_runtime")]
struct NativeAsyncLoop { owner: Arc<Owner> }
#[pymethods]
impl NativeAsyncLoop {
    #[new]
    fn new(py: Python<'_>) -> PyResult<Self> {
        let starting=OwnerStart::begin()?;
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let thread = std::thread::Builder::new().name("omni-python-continuations".into()).spawn(move || {
            ON_INTERNAL_LOOP.set(true);
            crate::bindings::python::with_python(|py| {
                let result = (|| -> PyResult<()> {
                    let asyncio = py.import("asyncio")?;
                    let event_loop = asyncio.call_method0("new_event_loop")?;
                    asyncio.call_method1("set_event_loop", (&event_loop,))?;
                    let _ = sender.send(Ok(event_loop.clone().unbind()));
                    event_loop.call_method0("run_forever")?;
                    event_loop.call_method0("close")?;
                    Ok(())
                })();
                if let Err(error) = result { let _ = sender.send(Err(error)); }
            });
        }).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let event_loop=match py.without_gil(move ||receiver.recv()) {
            Ok(Ok(event_loop))=>event_loop,
            outcome=>{
                // Construction was accepted before close sealed registration.
                // Join a failed startup before releasing its original slot.
                let failure=match outcome {Ok(Err(error))=>error,_=>PyRuntimeError::new_err("async loop failed to start")};
                py.without_gil(||thread.join()).map_err(|_|PyRuntimeError::new_err("async loop startup thread panicked"))?;
                return Err(failure);
            },
        };
        let owner = Arc::new(Owner {pid:std::process::id(), event_loop,external_loop:false,external_thread:Mutex::new(None),
            thread:Mutex::new(Some(thread)), close_busy:AtomicBool::new(false), admission_sealed:AtomicBool::new(false), close_complete:AtomicBool::new(false), state:Mutex::new((false, 0, 0, 0, 0)), progress:Condvar::new(), retained:Mutex::new(Default::default())});
        starting.finish(&owner);
        Ok(Self {owner})
    }
    /// Startup binding to a caller-owned business loop. This host owns only
    /// accepted callback receipts and progress; the loop lifetime stays external.
    #[staticmethod]
    fn from_loop(py:Python<'_>,event_loop:Py<PyAny>)->PyResult<Self>{
        let starting=OwnerStart::begin()?;
        if event_loop.bind(py).call_method0("is_closed")?.is_truthy()? {
            return Err(PyRuntimeError::new_err("cannot bind a closed business loop"));
        }
        if !event_loop.bind(py).call_method0("is_running")?.is_truthy()? {
            return Err(PyRuntimeError::new_err("business loop must be running at startup binding"));
        }
        let owner=Arc::new(Owner{pid:std::process::id(),event_loop,external_loop:true,external_thread:Mutex::new(None),
            thread:Mutex::new(None),close_busy:AtomicBool::new(false), admission_sealed:AtomicBool::new(false),close_complete:AtomicBool::new(false),
            state:Mutex::new((false,0,0,0,0)),progress:Condvar::new(),retained:Mutex::new(Default::default())});
        let on_loop=py.import("asyncio").and_then(|m|m.call_method0("get_running_loop"))
            .is_ok_and(|running|running.as_ptr()==owner.event_loop.as_ptr());
        if on_loop {*owner.external_thread.lock().unwrap()=Some(std::thread::current().id());}
        else {let registered=Py::new(py,ExternalThread{owner:owner.clone()})?;
            owner.event_loop.bind(py).call_method1("call_soon_threadsafe",(registered,))?;}
        starting.finish(&owner);
        Ok(Self{owner})
    }
    fn submit(&self, py: Python<'_>, coroutine: Py<PyAny>) -> PyResult<NativeLoopCall> {
        self.owner.check()?;
        let ready = Arc::new(AtomicBool::new(false));
        let completion = Arc::new(Mutex::new(Some(Vec::new())));
        // Allocate the completion callback before accepting physical work.
        let completed = Py::new(py, Completed {owner:self.owner.clone(), ready:ready.clone(), completion:completion.clone()})?;
        let accepted = {
            let mut state = self.owner.state.lock().unwrap();
            if state.0 || self.owner.admission_sealed.load(Ordering::Acquire) { false } else { state.1 += 1; true }
        };
        if !accepted {
            coroutine.call_method0(py, "close")?;
            return Err(PyRuntimeError::new_err("async loop is closed"));
        }
        let submitted = py.import("asyncio").and_then(|asyncio|
            asyncio.call_method1("run_coroutine_threadsafe",
                (coroutine.bind(py), self.owner.event_loop.bind(py))));
        let future = match submitted {
            Ok(future) => future,
            Err(error) => {
                {let mut state=self.owner.state.lock().unwrap();state.1-=1;state.2=state.2.wrapping_add(1);}
                self.owner.progress.notify_all();
                let _ = coroutine.call_method0(py, "close");
                return Err(error);
            }
        };
        // Once scheduled, do not decrement the active count on registration
        // failure: retaining an undrained owner is safer than stopping live IO.
        future.call_method1("add_done_callback", (completed,))?;
        Ok(NativeLoopCall {pid:std::process::id(), future:future.unbind(), ready, owner:self.owner.clone(), completion})
    }

    /// Retain one original callback and its compute projection until explicit
    /// cleanup succeeds. The key is supplied by the caller's existing protocol;
    /// it is correlation only, never authority to allocate or release MM data.
    /// Registration runs on this loop so the callback cannot begin before its
    /// projection is retained, including partially prepared input/output views.
    fn submit_retained(&self, py: Python<'_>, key: String, payload: Py<PyAny>,
        coroutine: Py<PyAny>) -> PyResult<Py<NativeLoopCall>> {
        let reserve = (|| {
            self.owner.check()?;
            if !self.owner.on_owner_thread() {
                return Err(PyRuntimeError::new_err("retained submission requires its owner loop"));
            }
            if key.is_empty() {return Err(PyRuntimeError::new_err("retained call needs protocol identity"));}
            // Serialize admission with close; use the same state→registry
            // lock order so shutdown cannot pass between reserve and submit.
            let state = self.owner.state.lock().unwrap();
            if state.0 || self.owner.admission_sealed.load(Ordering::Acquire) {return Err(PyRuntimeError::new_err("async loop is closed"));}
            let mut entries = self.owner.retained.lock().unwrap();
            if entries.contains_key(&key) {
                return Err(PyRuntimeError::new_err("retained call identity already registered"));
            }
            entries.insert(key.clone(), RetainedCall {native_projection:false,payload, preparation:None,
                cleanup:None, claimed:false, cleaning:false, cleanup_waiters:Vec::new()});
            Ok(())
        })();
        if let Err(error) = reserve {
            let _ = coroutine.call_method0(py, "close");
            return Err(error);
        }
        // A submit failure may occur after scheduling. Keep the projection:
        // neither absence of a receipt nor callback failure is a cleanup fence.
        let call = Py::new(py, self.submit(py, coroutine)?)?;
        self.owner.retained.lock().unwrap().get_mut(&key).unwrap().preparation = Some(call.clone_ref(py));
        Ok(call)
    }

    #[getter]
    fn retained_count(&self) -> PyResult<usize> {
        self.owner.check()?;
        Ok(self.owner.retained.lock().unwrap().len())
    }

    fn retained_preparation(&self, py: Python<'_>, key:&str) -> PyResult<Py<NativeLoopCall>> {
        self.owner.check()?;
        let entries = self.owner.retained.lock().unwrap();
        let entry = entries.get(key)
            .ok_or_else(||PyRuntimeError::new_err("retained call identity is absent"))?;
        if entry.native_projection { return Err(PyRuntimeError::new_err("native retained projection is not a Python call")); }
        entry.preparation.as_ref().map(|call|call.clone_ref(py))
            .ok_or_else(||PyRuntimeError::new_err("retained preparation receipt is absent"))
    }

    /// Borrowing for cleanup does not consume generation admission. Callers
    /// must join retained_preparation before touching partially prepared views.
    fn retained_payload(&self, py: Python<'_>, key:&str) -> PyResult<Py<PyAny>> {
        self.owner.check()?;
        let entries = self.owner.retained.lock().unwrap();
        let entry = entries.get(key).ok_or_else(||PyRuntimeError::new_err("retained call identity is absent"))?;
        if entry.native_projection { return Err(PyRuntimeError::new_err("native retained projection is not a Python call")); }
        Ok(entry.payload.clone_ref(py))
    }

    fn claim_retained(&self, py: Python<'_>, key:&str) -> PyResult<Py<PyAny>> {
        let call = self.retained_preparation(py, key)?;
        // Inspect the original completion outside the registry lock. A failed
        // preparation remains retained for discard, but cannot admit compute.
        call.borrow(py).result(py)?;
        let mut entries = self.owner.retained.lock().unwrap();
        let entry = entries.get_mut(key)
            .ok_or_else(||PyRuntimeError::new_err("retained call identity is absent"))?;
        if entry.preparation.as_ref().map(|current|current.as_ptr()) != Some(call.as_ptr()) {
            return Err(PyRuntimeError::new_err("retained preparation identity changed"));
        }
        if entry.claimed || entry.cleaning {
            return Err(PyRuntimeError::new_err("retained call already claimed or cleaning"));
        }
        entry.claimed = true;
        Ok(entry.payload.clone_ref(py))
    }

    /// Cleanup uses this same continuation owner and original retained payload.
    /// Repeated observations return the same receipt, never run a second body.
    fn cleanup_retained(&self, py: Python<'_>, key:&str, coroutine:Py<PyAny>,
        claimed:bool) -> PyResult<Py<NativeLoopCall>> {
        let reserve = (|| {
            self.owner.check()?;
            if !self.owner.on_owner_thread() {
                return Err(PyRuntimeError::new_err("retained cleanup requires its owner loop"));
            }
            let prep = self.retained_preparation(py, key)?;
            if !prep.borrow(py).done(py)? {
                return Err(PyRuntimeError::new_err("retained preparation must complete before cleanup"));
            }
            let mut entries = self.owner.retained.lock().unwrap();
            let entry = entries.get_mut(key)
                .ok_or_else(||PyRuntimeError::new_err("retained call identity is absent"))?;
            if entry.preparation.as_ref().map(|current|current.as_ptr()) != Some(prep.as_ptr()) {
                return Err(PyRuntimeError::new_err("retained preparation identity changed"));
            }
            if entry.claimed != claimed {
                return Err(PyRuntimeError::new_err("retained cleanup admission phase differs"));
            }
            if entry.cleaning {
                return entry.cleanup.as_ref().map(|call|Some(call.clone_ref(py)))
                    .ok_or_else(||PyRuntimeError::new_err("retained cleanup receipt is unconfirmed"));
            }
            entry.cleaning = true;
            Ok(None)
        })();
        match reserve {
            Err(error) => {let _ = coroutine.call_method0(py, "close"); Err(error)},
            Ok(Some(call)) => {coroutine.call_method0(py, "close")?; Ok(call)},
            Ok(None) => {
                let result = self.submit(py, coroutine).and_then(|call|Py::new(py, call));
                let waiters = {
                    let mut entries = self.owner.retained.lock().unwrap();
                    let entry = entries.get_mut(key).unwrap();
                    if let Ok(call) = &result {entry.cleanup = Some(call.clone_ref(py));}
                    std::mem::take(&mut entry.cleanup_waiters)
                };
                // Resolve the shared native promises outside the registry lock.
                // Failure after scheduling remains unconfirmed, never an ACK.
                for waiter in waiters {
                    waiter.resolve(result.as_ref().map(|call|call.clone_ref(py))
                        .map_err(|error|format!("retained cleanup submission unconfirmed: {error}")));
                }
                result
            },
        }
    }

    fn retained_claimed(&self, key:&str) -> PyResult<bool> {
        self.owner.check()?;
        let entries = self.owner.retained.lock().unwrap();
        let entry = entries.get(key).ok_or_else(||PyRuntimeError::new_err("retained call identity is absent"))?;
        if entry.native_projection { return Err(PyRuntimeError::new_err("native retained projection is not a Python call")); }
        Ok(entry.claimed)
    }

    /// Wait for registration of this activation's original cleanup receipt.
    /// Its body may start later on the compute owner; absence is not completion.
    fn wait_retained_cleanup_async(&self, py:Python<'_>, key:&str,
        event_loop:Py<PyAny>, port:&crate::bindings::future::NativeCompletionPort)
        -> PyResult<Py<PyAny>> {
        self.owner.check()?;
        let (resolver, waiter) = crate::promise::promise();
        let immediate = {
            let mut entries = self.owner.retained.lock().unwrap();
            let entry = entries.get_mut(key)
                .ok_or_else(||PyRuntimeError::new_err("retained call identity is absent"))?;
            if entry.native_projection { return Err(PyRuntimeError::new_err("native retained projection is not a Python call")); }
            if let Some(call) = &entry.cleanup {Some((resolver, Ok(call.clone_ref(py))))}
            else if entry.cleaning {Some((resolver, Err("retained cleanup receipt is unconfirmed".into())))}
            else {entry.cleanup_waiters.push(resolver); None}
        };
        if let Some((resolver, result)) = immediate {resolver.resolve(result);}
        let owner = self.owner.clone();
        crate::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let _owner = owner;
            waiter.await.ok_or_else(||PyRuntimeError::new_err("retained cleanup observer lost"))?
                .map_err(PyRuntimeError::new_err)
        },|call,_py|Ok(call.into_any()),|error:PyErr|error,||Ok(()))
    }

    /// Drop the projection only after its exact cleanup callback succeeded.
    /// This is a callback fence, not an independent MM physical-completion proof:
    /// the domain cleanup body must await all original native resource fences.
    fn release_retained(&self, py: Python<'_>, key:&str) -> PyResult<()> {
        self.owner.check()?;
        self.retained_preparation(py, key)?;
        let call = self.owner.retained.lock().unwrap().get(key)
            .and_then(|entry|entry.cleanup.as_ref()).map(|call|call.clone_ref(py))
            .ok_or_else(||PyRuntimeError::new_err("retained cleanup receipt is absent"))?;
        call.borrow(py).result(py)?;
        let removed = {
            let mut entries = self.owner.retained.lock().unwrap();
            if entries.get(key).and_then(|entry|entry.cleanup.as_ref())
                    .map(|current|current.as_ptr()) != Some(call.as_ptr()) {
                return Err(PyRuntimeError::new_err("retained cleanup identity changed"));
            }
            entries.remove(key)
        };
        // Python destructors may reenter the native owner. Never drop the
        // payload or its original callbacks under the registry mutex.
        drop(removed);
        Ok(())
    }

    /// A synchronous compute host can yield its GIL while no batch is runnable.
    /// A loop completion wakes it; the bound also covers independently owned
    /// native Futures and keeps socket/cancel polling responsive. Bound native
    /// observations wake this same owner; unconsumed ready observations make
    /// the wait return immediately, including completion before wait entry.
    #[pyo3(signature=(timeout_ms=1))]
    fn wait_for_progress(&self, py: Python<'_>, timeout_ms:u64) -> PyResult<()> {
        self.owner.check()?;
        if self.owner.on_owner_thread(){return Err(PyRuntimeError::new_err("async owner loop cannot block on progress"));}
        if timeout_ms > 1000 {return Err(PyRuntimeError::new_err("progress wait exceeds 1000 ms"));}
        py.without_gil(|| {
            let state = self.owner.state.lock().unwrap();
            self.owner.wait_locked(state,std::time::Duration::from_millis(timeout_ms));
        });
        Ok(())
    }

    #[getter]
    fn closed(&self)->PyResult<bool>{self.owner.check()?;Ok(self.owner.close_complete.load(Ordering::Acquire))}
    #[getter]
    fn pending_count(&self)->PyResult<usize>{self.owner.check()?;Ok(self.owner.state.lock().unwrap().1)}
    fn close(&self, py: Python<'_>) -> PyResult<()> { self.owner.close(py) }
}

fn close_async_loops(py: Python<'_>) -> PyResult<()> {
    let registry=OWNERS.get_or_init(Default::default).map_err(PyRuntimeError::new_err)?;
    let owners=py.without_gil(|| {
        let mut state=registry.state.lock().unwrap();state.closed=true;
        while state.starting!=0 {state=registry.progress.wait(state).unwrap();}
        state.owners.clone()
    });
    let mut failure = None;
    for owner in owners {
        if let Err(error) = owner.close(py) { failure.get_or_insert(error); }
    }
    match failure { Some(error) => Err(error), None => Ok(()) }
}
fn check_async_shutdown(py:Python<'_>)->PyResult<()> {
    if ON_INTERNAL_LOOP.get() {return Err(PyRuntimeError::new_err("native host shutdown cannot run on its original business loop"));}
    let running=py.import("asyncio")?.call_method0("get_running_loop").ok();
    let Some(registry)=OWNERS.get() else {return Ok(());};
    let owners=registry.state.lock().unwrap().owners.clone();
    for owner in owners {
        owner.check()?;
        if running.as_ref().is_some_and(|value|value.as_ptr()==owner.event_loop.as_ptr())
            || owner.on_owner_thread() && (!owner.external_loop || owner.event_loop.bind(py).call_method0("is_running")?.is_truthy()?) {
            return Err(PyRuntimeError::new_err("native host shutdown cannot run on its original business loop"));
        }
    }
    Ok(())
}
fn freeze_async_loop_registry(py:Python<'_>)->PyResult<()> {
    let registry=OWNERS.get_or_init(Default::default).map_err(PyRuntimeError::new_err)?;
    py.without_gil(|| {
        let mut state=registry.state.lock().unwrap();state.closed=true;
        while state.starting!=0 {state=registry.progress.wait(state).unwrap();}
    });
    Ok(())
}
fn seal_async_loops(_py:Python<'_>)->PyResult<()> {
    let registry=OWNERS.get_or_init(Default::default).map_err(PyRuntimeError::new_err)?;
    let owners={
        let state=registry.state.lock().unwrap();
        if !state.closed || state.starting!=0 {return Err(PyRuntimeError::new_err("native async host startup is unconfirmed"));}
        state.owners.clone()
    };
    let mut failure=None;
    // This seal phase never releases GIL or calls Python. All extensions finish
    // sealing/checking before any Python caller can observe a partial barrier.
    // A busy owner's admission stays open; accepted retained cleanup continues
    // when the group rolls back all idle seals before returning the error.
    for owner in owners {
        owner.check()?;
        let state=owner.state.lock().unwrap();
        if !owner.retained.lock().unwrap().is_empty() {
            failure.get_or_insert_with(||PyRuntimeError::new_err("async loop has undrained retained calls"));
        } else if state.1!=0 || state.4!=0 {
            failure.get_or_insert_with(||PyRuntimeError::new_err("async loop has undrained operations or native observations"));
        } else {owner.admission_sealed.store(true,Ordering::Release);}
    }
    match failure {Some(error)=>Err(error),None=>Ok(())}
}
fn unseal_async_loops(_py:Python<'_>)->PyResult<()> {
    let registry=OWNERS.get_or_init(Default::default).map_err(PyRuntimeError::new_err)?;
    let owners=registry.state.lock().unwrap().owners.clone();
    for owner in owners {
        owner.check()?;
        let state=owner.state.lock().unwrap();
        if !state.0 {owner.admission_sealed.store(false,Ordering::Release);}
    }
    Ok(())
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeAsyncLoop>()?;
    module.add_class::<NativeLoopCall>()?;
    super::host_close::register(module,0,true,check_async_shutdown)?;
    super::host_close::register(module,1,true,freeze_async_loop_registry)?;
    super::host_close::register_with_rollback(module,2,true,seal_async_loops,Some(unseal_async_loops))?;
    super::host_close::register(module,3,false,close_async_loops)?;
    Ok(())
}


#[cfg(test)]
mod native_progress_tests {
    use super::*;
    fn owner(py:Python<'_>)->Arc<Owner> {
        Arc::new(Owner {pid:std::process::id(),event_loop:py.None(),external_loop:false,external_thread:Mutex::new(None),thread:Mutex::new(None), close_busy:AtomicBool::new(false), admission_sealed:AtomicBool::new(false), close_complete:AtomicBool::new(false),
            state:Mutex::new((false,0,0,0,0)),progress:Condvar::new(),retained:Mutex::new(Default::default())})
    }
    #[test]
    fn native_only_completion_wakes_original_wait_without_python_operation() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let owner=owner(py);let loop_owner=NativeAsyncLoop {owner:owner.clone()};
            let observation=NativeProgress {owner:owner.clone()}.observe().unwrap();
            assert_eq!(owner.state.lock().unwrap().1,0);
            // Receiving entered while the worker holds state, then taking
            // that mutex, proves it has reached the actual Condvar wait.
            let (entered,ready)=std::sync::mpsc::sync_channel(1);
            let (finished,result)=std::sync::mpsc::sync_channel(1);
            let target=owner.clone();
            let worker=std::thread::spawn(move || {
                let state=target.state.lock().unwrap();entered.send(()).unwrap();
                target.wait_locked(state,std::time::Duration::from_secs(1));
                finished.send(()).unwrap();
            });
            ready.recv().unwrap();
            {let _state=owner.state.lock().unwrap();
                assert!(matches!(result.try_recv(),Err(std::sync::mpsc::TryRecvError::Empty)));}
            observation.signal().unwrap();
            result.recv_timeout(std::time::Duration::from_millis(750)).unwrap();
            worker.join().unwrap();assert_eq!(owner.state.lock().unwrap().3,1);
            assert!(loop_owner.close(py).unwrap_err().to_string().contains("native observations"));
            observation.observed();assert_eq!(owner.state.lock().unwrap().4,0);
        });
    }
    #[test]
    fn bounded_wait_wakes_on_signal_timeout_and_close() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let owner = owner(py);
            let progress = NativeProgress { owner: owner.clone() };
            let observation = progress.observe().unwrap();
            let flag = Arc::new(AtomicBool::new(false));
            let worker_flag = flag.clone();
            let worker_obs = observation.clone();
            let worker = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(5));
                worker_flag.store(true, Ordering::Release);
                worker_obs.signal().unwrap();
            });
            let started = std::time::Instant::now();
            let ready_flag = flag.clone();
            let ok = progress
                .wait_until_progress_or_timeout(
                    py,
                    std::time::Duration::from_millis(200),
                    move || ready_flag.load(Ordering::Acquire),
                )
                .unwrap();
            assert!(ok);
            assert!(started.elapsed() < std::time::Duration::from_millis(100));
            worker.join().unwrap();
            observation.observed();

            let timeout_started = std::time::Instant::now();
            let timed_out = progress
                .wait_until_progress_or_timeout(
                    py,
                    std::time::Duration::from_millis(8),
                    || false,
                )
                .unwrap();
            assert!(!timed_out);
            assert!(timeout_started.elapsed() >= std::time::Duration::from_millis(6));
            assert!(timeout_started.elapsed() < std::time::Duration::from_millis(100));

            owner.state.lock().unwrap().0 = true;
            let closed_ok = progress
                .wait_until_progress_or_timeout(
                    py,
                    std::time::Duration::from_millis(200),
                    || false,
                )
                .unwrap();
            assert!(!closed_ok);
        });
    }
    #[test]
    fn completion_before_wait_stays_ready_until_consumed_and_drop_only_detaches() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let owner=owner(py);let host=NativeAsyncLoop {owner:owner.clone()};
            let progress=NativeProgress {owner:owner.clone()};
            let observer=progress.observe().unwrap();observer.signal().unwrap();
            let began=std::time::Instant::now();host.wait_for_progress(py,1000).unwrap();
            assert!(began.elapsed()<std::time::Duration::from_millis(250));
            observer.observed();
            let pending=progress.observe().unwrap();
            observer.signal().unwrap(); // A consumed earlier phase cannot ready its successor.
            {let state=owner.state.lock().unwrap();assert_eq!((state.3,state.4),(0,1));}
            drop(pending);
            assert_eq!(owner.state.lock().unwrap().4,0);
        });
    }
}

#[cfg(test)]
mod native_notification_failure_tests {
    use super::*;
    #[test]
    fn failed_port_notification_wakes_original_host_and_cannot_close_unconsumed() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let owner=Arc::new(Owner {pid:std::process::id(),event_loop:py.None(),external_loop:false,external_thread:Mutex::new(None),thread:Mutex::new(None), close_busy:AtomicBool::new(false), admission_sealed:AtomicBool::new(false), close_complete:AtomicBool::new(false),
                state:Mutex::new((false,0,0,0,0)),progress:Condvar::new(),retained:Mutex::new(Default::default())});
            let host=NativeAsyncLoop {owner:owner.clone()};
            let observation=NativeProgress {owner:owner.clone()}.observe().unwrap();
            let mut port=crate::completion_port::CompletionPort::new(1).unwrap();
            let ticket=port.submitter().reserve().unwrap();port.close();
            // Notification failure returns the actual payload to its original
            // transaction. Its native progress edge still wakes the host to
            // observe Unknown; it is not a successful physical IO receipt.
            let original=match ticket.complete("original transaction retained") {
                Err(crate::completion_port::CompleteError::Closed(payload))=>payload,
                _=>panic!("closed port must preserve its original payload"),
            };
            observation.signal().unwrap();
            let began=std::time::Instant::now();host.wait_for_progress(py,1000).unwrap();
            assert!(began.elapsed()<std::time::Duration::from_millis(250));
            assert_eq!(original,"original transaction retained");
            assert!(host.close(py).is_err());observation.observed();
            assert_eq!(owner.state.lock().unwrap().4,0);
        });
    }
}

#[cfg(test)]
mod native_business_receipt_tests {
    use super::*;
    #[test]
    fn dropped_business_observer_keeps_original_loop_callback_owned_until_completion() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let host = NativeAsyncLoop::new(py).unwrap();
            let callback = PyModule::from_code(
                py,
                c"async def callback(gate):\n    return await gate\n",
                c"business_receipt_contract.py",
                c"business_receipt_contract",
            )
            .unwrap()
            .getattr("callback")
            .unwrap()
            .unbind();
            let gate = host
                .owner
                .event_loop
                .call_method0(py, "create_future")
                .unwrap();
            let args = pyo3::types::PyTuple::new(py, [gate.bind(py)]).unwrap();
            let receipt = NativeProgress {
                owner: host.owner.clone(),
            }
            .submit_business(py, &callback, &args)
            .unwrap();
            drop(receipt); // Delivery observation cannot cancel the accepted business.
            assert_eq!(host.owner.state.lock().unwrap().1, 1);
            assert!(host.close(py).is_err());
            host.owner
                .event_loop
                .call_method1(
                    py,
                    "call_soon_threadsafe",
                    (gate.getattr(py, "set_result").unwrap(), 7),
                )
                .unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while host.owner.state.lock().unwrap().1 != 0 {
                assert!(std::time::Instant::now() < deadline);
                host.wait_for_progress(py, 10).unwrap();
            }
            assert_eq!(
                gate.call_method0(py, "result")
                    .unwrap()
                    .extract::<i32>(py)
                    .unwrap(),
                7
            );
            host.close(py).unwrap();
        });
    }
    #[test]
    fn retained_business_receipt_requires_exact_original_loop_and_does_not_replay() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let host=NativeAsyncLoop::new(py).unwrap();
            let other=NativeAsyncLoop::new(py).unwrap();
            let module=PyModule::from_code(py,c"calls=[]\nasync def callback():\n calls.append(1)\n return 19\n",c"retained_business.py",c"retained_business").unwrap();
            let coroutine=module.getattr("callback").unwrap().call0().unwrap().unbind();
            let original=Py::new(py,host.submit(py,coroutine).unwrap()).unwrap();
            let progress=NativeProgress {owner:host.owner.clone()};
            assert!(progress.retain_business(py,py.None().bind(py)).is_err());
            assert!(NativeProgress {owner:other.owner.clone()}.retain_business(py,original.bind(py).as_any()).is_err());
            for _ in 0..2 {
                let receipt=progress.retain_business(py,original.bind(py).as_any()).unwrap();
                let result=py.without_gil(||crate::task::block_on(receipt.join())).unwrap();
                assert_eq!(result.extract::<i32>(py).unwrap(),19);
            }
            assert_eq!(module.getattr("calls").unwrap().len().unwrap(),1);
            host.close(py).unwrap();other.close(py).unwrap();
        });
    }
    #[test]
    fn owned_business_join_preserves_error_and_original_loop_remains_reusable() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let host = NativeAsyncLoop::new(py).unwrap();
            let module=PyModule::from_code(py,c"import asyncio\nasync def callback():\n    await asyncio.sleep(0)\n    raise ValueError('business drain failed')\nasync def healthy():\n    await asyncio.sleep(0)\n    return 11\n",c"business_receipt_error.py",c"business_receipt_error").unwrap();
            let progress = NativeProgress {
                owner: host.owner.clone(),
            };
            let empty = pyo3::types::PyTuple::empty(py);
            let receipt = progress
                .submit_business(py, &module.getattr("callback").unwrap().unbind(), &empty)
                .unwrap();
            let error = py
                .without_gil(|| crate::task::block_on(receipt.join()))
                .unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert!(error.to_string().contains("business drain failed"));
            let receipt = progress
                .submit_business(py, &module.getattr("healthy").unwrap().unbind(), &empty)
                .unwrap();
            let result = py
                .without_gil(|| crate::task::block_on(receipt.join()))
                .unwrap();
            assert_eq!(result.extract::<i32>(py).unwrap(), 11);
            host.close(py).unwrap();
        });
    }
}

#[cfg(test)]
mod native_retained_projection_tests {
    use super::*;
    #[test]
    fn native_projection_uses_original_table_and_drops_reentrant_payload_outside_lock() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let host = NativeAsyncLoop::new(py).unwrap();
            let progress = NativeProgress {
                owner: host.owner.clone(),
            };
            let host = Py::new(py, host).unwrap();
            let module = PyModule::from_code(py,
                c"events=[]\nclass Payload:\n    def __del__(self):\n        events.append(host.retained_count)\n",
                c"native_retained_projection.py", c"native_retained_projection").unwrap();
            module.setattr("host", host.clone_ref(py)).unwrap();
            let payload = module.getattr("Payload").unwrap().call0().unwrap().unbind();
            let retained = progress.retain_projection(payload).unwrap();
            assert_eq!(host.borrow(py).retained_count().unwrap(), 1);
            assert!(host
                .borrow(py)
                .retained_payload(py, &retained.key)
                .unwrap_err()
                .to_string()
                .contains("not a Python call"));
            assert!(host.borrow(py).close(py).is_err());
            retained.release_after_drain().unwrap();
            assert_eq!(
                module
                    .getattr("events")
                    .unwrap()
                    .extract::<Vec<usize>>()
                    .unwrap(),
                vec![0]
            );
            assert_eq!(host.borrow(py).retained_count().unwrap(), 0);
            host.borrow(py).close(py).unwrap();
        });
    }
}

#[cfg(test)]
mod classified_business_join_tests {
    use super::*;
    #[test]
    fn original_receipt_distinguishes_returned_error_from_completion_transport_loss() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let host=NativeAsyncLoop::new(py).unwrap();
            let module=PyModule::from_code(py,c"async def fail():\n raise ValueError('ordinary callback failure')\n",c"classified_join.py",c"classified_join").unwrap();
            let progress=NativeProgress {owner:host.owner.clone()};
            let receipt=progress.submit_business(py,&module.getattr("fail").unwrap().unbind(),&pyo3::types::PyTuple::empty(py)).unwrap();
            let result=py.without_gil(||crate::task::block_on(receipt.join_classified()));
            match result {
                Err(BusinessJoinFailure::Completed(error))=>assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py)),
                _=>panic!("completed callback must preserve its ordinary typed error"),
            }
            // Replace only this receipt's completion transport after actual
            // callback completion. The original owner is still available.
            *receipt.call.completion.lock().unwrap()=Some(Vec::new());
            let lost=receipt.call.completion.clone();
            let releaser=std::thread::spawn(move||loop {
                let waiters={let mut state=lost.lock().unwrap();
                    if state.as_ref().is_some_and(|waiters|!waiters.is_empty()){state.take()}else{None}};
                if let Some(waiters)=waiters{drop(waiters);break;}
                std::thread::yield_now();
            });
            let result=py.without_gil(||crate::task::block_on(receipt.join_classified()));
            assert!(matches!(result,Err(BusinessJoinFailure::Unconfirmed(_))));
            releaser.join().unwrap();
            host.close(py).unwrap();
        });
    }
}
