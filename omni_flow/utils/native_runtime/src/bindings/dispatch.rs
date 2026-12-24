//! Owner-loop Python calls. Native producers enqueue closures without acquiring
//! the GIL. Every accepted call reserves its cancellation delivery in advance.
//! The domain owner must drain accepted business before closing this port.
use crate::completion_port::{CompletionPort, Submitter, Ticket};
use crate::bindings::python::PythonBoundary as _;
use crate::promise::{promise, Promise, Resolver};
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::{os::fd::AsRawFd, sync::{Arc, Mutex, atomic::{AtomicBool,Ordering}}};

mod scope;

type Job = Box<dyn for<'py> FnOnce(Python<'py>) + Send>;
#[derive(Clone)]
pub struct DispatchSender { sender: Submitter<Job>, active: Arc<ActiveCalls> }
type Target=Arc<Mutex<Option<Arc<Py<PyAny>>>>>;
struct ActiveEntry {target:std::sync::Weak<Mutex<Option<Arc<Py<PyAny>>>>>,unconfirmed:Option<Py<AsyncCompletion>>}
struct ActiveState {
    accepting:bool, next:u64,
    calls:std::collections::HashMap<u64,ActiveEntry>,
    waiters:Vec<Resolver<()>>,
    close_running:bool, close_result:Option<Result<(),String>>,
    close_waiters:Vec<Resolver<Result<(),String>>>,
}
struct ActiveCalls {pid:u32,state:Mutex<ActiveState>}
impl Default for ActiveCalls {
    fn default()->Self {Self {pid:std::process::id(),state:Mutex::new(ActiveState {
        accepting:true,next:1,calls:Default::default(),waiters:vec![],
        close_running:false,close_result:None,close_waiters:vec![],
    })}}
}
struct ActiveCall {active:Arc<ActiveCalls>,id:u64,contexts:Arc<scope::CallContexts>}
/// Keep a native callback sequence in the original dispatcher drain ledger
/// between its business steps. No second task/close registry is introduced.
pub struct NativeActivity {_call:ActiveCall,_target:Target,_ticket:Ticket<Job>}
impl ActiveCalls {
    // This is the original port's close receipt, replacing the Python adapter's
    // close Task for native plans. Accepted calls still own the same drain.
    fn claim_close(&self)->Result<(bool,Promise<Result<(),String>>),String> {
        if self.pid!=std::process::id() {return Err("dispatch close inherited across fork".into());}
        let (ready,pending)=promise();
        let mut state=self.state.lock().unwrap();
        if let Some(result)=&state.close_result {
            let result=result.clone();drop(state);ready.resolve(result);return Ok((false,pending));
        }
        let owner=!state.close_running;
        state.close_running=true;state.close_waiters.push(ready);Ok((owner,pending))
    }
    fn complete_close(&self,result:Result<(),String>) {
        let waiters={let mut state=self.state.lock().unwrap();
            state.close_running=false;
            // Keep this attempt's failure on every issued receipt, while
            // allowing an explicit later shutdown attempt to retry.
            state.close_result=if result.is_ok() {Some(result.clone())} else {None};
            std::mem::take(&mut state.close_waiters)};
        for waiter in waiters {waiter.resolve(result.clone());}
    }

    fn ensure_confirmed(&self,py:Python<'_>)->PyResult<()> {
        if self.pid!=std::process::id() {return Err(PyRuntimeError::new_err("dispatch lifetime inherited across fork"));}
        let unconfirmed=self.state.lock().unwrap().calls.values().any(|entry|entry.unconfirmed.is_some());
        if unconfirmed {Err(unconfirmed_error(py,"Python dispatch callback completion is unconfirmed; original activity and resources remain retained"))}else{Ok(())}
    }
    fn retain_unconfirmed(self:&Arc<Self>,py:Python<'_>,completion:&Py<AsyncCompletion>) {
        let call=completion.borrow(py).active.lock().unwrap().as_ref().map(|call|call.id);
        if let Some(id)=call {
            let old={let mut state=self.state.lock().unwrap();
                state.calls.get_mut(&id).map(|entry|entry.unconfirmed.replace(completion.clone_ref(py)))};
            drop(old);
        }
    }
    fn accepting(&self)->bool {self.pid==std::process::id() && self.state.lock().unwrap().accepting}
    fn admit(self:&Arc<Self>,target:&Target)->Result<ActiveCall,String> {
        if self.pid!=std::process::id() {return Err("dispatch lifetime inherited across fork".into());}
        let mut state=self.state.lock().unwrap();
        if !state.accepting {return Err("Python dispatch is closing".into());}
        let id=state.next;
        state.next=id.checked_add(1).ok_or("dispatch call identity exhausted")?;
        state.calls.insert(id,ActiveEntry {target:Arc::downgrade(target),unconfirmed:None});
        Ok(ActiveCall {active:self.clone(),id,contexts:Arc::default()})
    }
    fn stop(&self)->Vec<Target> {
        let mut state=self.state.lock().unwrap();state.accepting=false;
        state.calls.values().filter_map(|entry|entry.target.upgrade()).collect()
    }
    fn drained(&self)->Promise<()> {
        let (ready,result)=promise();
        let ready={let mut state=self.state.lock().unwrap();
            if state.calls.is_empty() {Some(ready)} else {state.waiters.push(ready);None}};
        if let Some(ready)=ready {ready.resolve(());}
        result
    }
}
impl Drop for ActiveCall {
    fn drop(&mut self) {
        if self.active.pid!=std::process::id() {std::mem::forget(self.active.clone());return;}
        let (removed,waiters)={let mut state=self.active.state.lock().unwrap();
            let removed=state.calls.remove(&self.id);
            let waiters=if state.calls.is_empty() {std::mem::take(&mut state.waiters)} else {vec![]};(removed,waiters)};
        drop(removed);
        for ready in waiters {ready.resolve(());}
    }
}
pub struct DispatchedCall {
    pub result: Promise<PyResult<Arc<Py<PyAny>>>>,
    /// Original callback completion, separate from creation so streaming callers
    /// can consume/ACK while business runs and still join its physical epilogue.
    pub completion:Option<Promise<PyResult<()>>>,
    pub cancellation: Arc<DispatchCancellation>,
}
pub struct DispatchedResult<T> {
    pub result: Promise<T>,
    pub cancellation: Arc<DispatchCancellation>,
}
/// Cancelling an observer requests cancellation on the Python owner loop.
/// Construct eagerly so dropping before the first poll also cancels the call.
pub struct CancelOnDrop<T> {
    result: Promise<T>,
    cancellation: Option<Arc<DispatchCancellation>>,
}
impl<T> DispatchedResult<T> {
    pub fn cancel_on_drop(self) -> CancelOnDrop<T> {
        CancelOnDrop { result: self.result, cancellation: Some(self.cancellation) }
    }
}
impl<T> std::future::Future for CancelOnDrop<T> {
    type Output = Option<T>;
    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        let ready = std::pin::Pin::new(&mut this.result).poll(cx);
        if ready.is_ready() { this.cancellation.take(); }
        ready
    }
}
impl<T> Drop for CancelOnDrop<T> {
    fn drop(&mut self) {
        if let Some(cancellation) = self.cancellation.take() { cancellation.cancel(); }
    }
}
type Complete = Box<dyn for<'py> FnOnce(Python<'py>, PyResult<Py<PyAny>>) + Send>;
#[pyclass(frozen)]
struct AsyncCompletion {
    pid: u32,
    complete: Mutex<Option<Complete>>,
    adaptation_error:Mutex<Option<PyErr>>,
    active: Mutex<Option<ActiveCall>>,
    target: Arc<Mutex<Option<Arc<Py<PyAny>>>>>,
}
impl AsyncCompletion {
    fn settle(&self, py: Python<'_>, value: PyResult<Py<PyAny>>) {
        if self.pid != std::process::id() { return; }
        let complete = self.complete.lock().unwrap().take();
        let active=self.active.lock().unwrap().take();
        let restored=active.as_ref().map(|active|active.contexts.restore(py)).unwrap_or(Ok(()));
        let value=match (value,restored) {
            (Err(initial),Err(cleanup))=>Err(dispatch_cleanup_error(py,initial,cleanup,"dispatch context restore")),
            (Ok(_),Err(error))=>Err(error),(value,Ok(()))=>value,
        };
        let target = self.target.lock().unwrap().take();
        drop(target);
        let adaptation_error=self.adaptation_error.lock().unwrap().take();
        let value=match (adaptation_error,value) {
            (Some(initial),Err(cleanup))=>Err(dispatch_cleanup_error(py,initial,cleanup,"callback completion")),
            (Some(initial),Ok(_))=>Err(initial),(None,value)=>value,
        };
        if let Some(complete) = complete { complete(py, value); }
        drop(active);
    }
}
#[pymethods]
impl AsyncCompletion {
    fn __call__(&self, py: Python<'_>, task: &Bound<'_, PyAny>) {
        if self.pid == std::process::id() {
            self.settle(py, task.call_method0("result").map(Bound::unbind));
        }
    }
}
// Fork children must not run inherited completion closures or Python object
// destructors. No inherited mutex is acquired, even if it was held at fork.
impl Drop for AsyncCompletion {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            std::mem::forget(self.complete.get_mut().unwrap_or_else(|e|e.into_inner()).take());
            std::mem::forget(self.adaptation_error.get_mut().unwrap_or_else(|e|e.into_inner()).take());
            std::mem::forget(self.active.get_mut().unwrap_or_else(|e|e.into_inner()).take());
            std::mem::forget(self.target.clone());
        }
    }
}
pub struct DispatchCancellation {
    pid: u32,
    ticket: Mutex<Option<Ticket<Job>>>,
    target: Arc<Mutex<Option<Arc<Py<PyAny>>>>>,
}
impl Drop for DispatchCancellation {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            // Ticket has its own fork-aware drop; the target may own Python.
            std::mem::forget(self.target.clone());
        }
    }
}
impl DispatchCancellation {
    /// Nonblocking and Python-free, including the already-cancelled case.
    pub fn cancel(&self) {
        if self.pid != std::process::id() { return; }
        let ticket = self.ticket.lock().unwrap().take();
        if let Some(ticket) = ticket {
            let target = self.target.clone();
            let _ = ticket.complete(Box::new(move |py| {
                let target = target.lock().unwrap().clone();
                if let Some(target) = target {
                    // The Python async operation belongs to this very loop.
                    if let Err(error) = target.call_method0(py, "cancel") {
                        error.write_unraisable(py, Some(target.bind(py)));
                    }
                }
            }));
        }
    }
}
impl DispatchSender {
    pub fn hold_native(&self)->Result<NativeActivity,String> {
        let ticket=self.sender.reserve().map_err(|e|format!("native sequence admission: {e:?}"))?;
        let target=Arc::new(Mutex::new(None));
        let call=self.active.admit(&target)?;
        Ok(NativeActivity {_call:call,_target:target,_ticket:ticket})
    }
    /// Reject only a close which waits on this caller's still-live original
    /// dispatch activity. The capability is inherited by child finalizers.
    pub fn ensure_external_close(&self, py:Python<'_>)->PyResult<()> {
        scope::ensure_external(py,&self.active)
    }
    pub fn ensure_confirmed_close(&self,py:Python<'_>)->PyResult<()> {self.active.ensure_confirmed(py)}
    /// Short Python object adaptation on the owner loop. The result is native
    /// and no Python Future is created. Blocking user work belongs to the
    /// business session; IO must return through call_async instead.
    pub fn call_value<F,T>(&self, callback:F)->Result<Promise<PyResult<T>>,String>
    where F:for<'py> FnOnce(Python<'py>)->PyResult<T>+Send+'static,T:Send+'static {
        let ticket=self.sender.reserve().map_err(|e|format!("Python dispatch admission: {e:?}"))?;
        let target=Arc::new(Mutex::new(None));
        let active=self.active.admit(&target)?;
        let lifetime=self.active.clone();
        let (ready,result)=promise();
        ticket.complete(Box::new(move |py| {
            if !lifetime.accepting() {return;}
            let value=scope::with_call(py,&active,|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(py)))
                .unwrap_or_else(|_|Err(PyRuntimeError::new_err("Python adaptation panicked"))));
            let value=match (value,active.contexts.restore(py)) {
                (Err(initial),Err(cleanup))=>Err(dispatch_cleanup_error(py,initial,cleanup,"dispatch context restore")),
                (Ok(_),Err(error))=>Err(error),(value,Ok(()))=>value,
            };
            py.without_gil(move || {ready.resolve(value);drop(active);});
        })).map_err(|_|"Python dispatch port closed during submission".to_owned())?;
        Ok(result)
    }
    /// Await Python business and convert its terminal result on the owner loop.
    /// Native continuations receive T; they never call Python Future.result().
    pub fn call_async<F, C, T>(&self, callback: F, convert: C) -> Result<DispatchedResult<T>, String>
    where F: for<'py> FnOnce(Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static,
          C: for<'py> FnOnce(Python<'py>, PyResult<Py<PyAny>>) -> T + Send + 'static,
          T: Send + 'static {
        let call = self.sender.reserve().map_err(|e| format!("Python dispatch admission: {e:?}"))?;
        let cancel = self.sender.reserve().map_err(|e| format!("Python cancellation admission: {e:?}"))?;
        let target = Arc::new(Mutex::new(None));
        let active=self.active.admit(&target)?;
        let lifetime=self.active.clone();
        let cancellation = Arc::new(DispatchCancellation {pid:std::process::id(),ticket: Mutex::new(Some(cancel)), target: target.clone()});
        let (resolve, result) = promise();
        call.complete(Box::new(move |py| {
            if !lifetime.accepting() {return;}
            let complete: Complete = Box::new(move |py, result| {resolve.resolve(convert(py, result));});
            let scope=match scope::for_call(py,&active) {Ok(scope)=>scope,Err(error)=>{complete(py,Err(error));return;}};
            let completion = match Py::new(py, AsyncCompletion {pid:std::process::id(),complete:Mutex::new(Some(complete)),adaptation_error:Mutex::new(None), active:Mutex::new(Some(active)), target:target.clone()}) {
                Ok(completion) => completion,
                Err(error) => {error.write_unraisable(py, None); return;}
            };
            let (created,reset_error) = scope::with_scope_result(py,&scope,|| {
            let created = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(py)))
                .unwrap_or_else(|_| Err(PyRuntimeError::new_err("Python dispatch callback panicked")));
            // Call sites may return a coroutine or an existing asyncio/native
            // future. Normalize on the owner loop, in this shared boundary.
            let created=created.and_then(|value| {
                if value.bind(py).hasattr("add_done_callback")? {return Ok(value);}
                match py.import("omni_flow.utils.native_runtime.calls")?.call_method1("normalize_dispatch_awaitable",(value.bind(py),)) {
                    Ok(task)=>Ok(task.unbind()),
                    Err(error)=>{let _=value.call_method0(py,"close");Err(error)},
                }
            });
            created
            });
            match created {
                Err(error) => completion.borrow(py).settle(py, Err(match reset_error {Some(reset)=>dispatch_cleanup_error(py,error,reset,"dispatch scope reset"),None=>error})),
                Ok(task) => {
                    let adaptation_error=merge_adaptation_errors(py,reset_error,scope::bind_task(py,&scope,&task).err());
                    let cancel=adaptation_error.is_some();
                    *completion.borrow(py).adaptation_error.lock().unwrap()=adaptation_error;
                    let task = Arc::new(task);
                    *target.lock().unwrap() = Some(task.clone());
                    if let Err(error)=register_completion(py,task.as_ref(),&completion,false) {
                        {let prior=completion.borrow(py).adaptation_error.lock().unwrap().take();*completion.borrow(py).adaptation_error.lock().unwrap()=merge_adaptation_errors(py,prior,Some(error));}
                        lifetime.retain_unconfirmed(py,&completion);
                        let _=task.call_method0(py,"cancel");
                    } else if cancel || !lifetime.accepting() {
                        let _=task.call_method0(py,"cancel");
                    }
                }
            }
        })).map_err(|_| "Python dispatch port closed during submission".to_owned())?;
        Ok(DispatchedResult {result, cancellation})
    }
    pub fn call<F>(&self, callback: F) -> Result<DispatchedCall, String>
    where F: for<'py> FnOnce(Python<'py>) -> PyResult<Py<PyAny>> + Send + 'static {
        let call = self.sender.reserve().map_err(|e| format!("Python dispatch admission: {e:?}"))?;
        let cancel = self.sender.reserve().map_err(|e| format!("Python cancellation admission: {e:?}"))?;
        let target = Arc::new(Mutex::new(None));
        let active=self.active.admit(&target)?;
        let lifetime=self.active.clone();
        let cancellation = Arc::new(DispatchCancellation {pid:std::process::id(),ticket: Mutex::new(Some(cancel)), target: target.clone()});
        let (resolve, result) = promise();let (completed,completion)=promise();
        call.complete(Box::new(move |py| {
            if !lifetime.accepting() {return;}
            let mut active=Some(active);let mut completed=Some(completed);
            let scope=match scope::for_call(py,active.as_ref().unwrap()) {Ok(scope)=>scope,Err(error)=>{completed.take().unwrap().resolve(Err(error.clone_ref(py)));resolve.resolve(Err(error));return;}};
            let (created,reset_error) = scope::with_scope_result(py,&scope,|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(py)))
                .unwrap_or_else(|_| Err(PyRuntimeError::new_err("Python dispatch callback panicked"))))
;
            let result=created.map_err(|error|match reset_error.as_ref() {Some(reset)=>dispatch_cleanup_error(py,error,reset.clone_ref(py),"dispatch scope reset"),None=>error})
                .and_then(|value| {
                    let value=Arc::new(value);
                    *target.lock().unwrap()=Some(value.clone());
                    if value.bind(py).hasattr("add_done_callback")? {
                        let adaptation_error=merge_adaptation_errors(py,reset_error,scope::bind_task(py,&scope,value.as_ref()).err());
                        let cancel=adaptation_error.is_some();
                        let done=completed.take().unwrap();
                        let completion=Py::new(py,AsyncCompletion {pid:std::process::id(),complete:Mutex::new(Some(Box::new(move |_,result|{done.resolve(result.map(|_|()));}))),adaptation_error:Mutex::new(adaptation_error),
                            active:Mutex::new(active.take()),target:target.clone()})?;
                        if let Err(error)=register_completion(py,value.as_ref(),&completion,true) {
                            let failure=unconfirmed_error(py,&format!("Python dispatch result rejected typed completion: {error}"));
                            {let prior=completion.borrow(py).adaptation_error.lock().unwrap().take();*completion.borrow(py).adaptation_error.lock().unwrap()=merge_adaptation_errors(py,prior,Some(error));}
                            lifetime.retain_unconfirmed(py,&completion);
                            let _=value.call_method0(py,"cancel");
                            return Err(failure);
                        }
                        if cancel || !lifetime.accepting() {let _=value.call_method0(py,"cancel");}
                    } else if let Some(error)=reset_error {return Err(error);}
                    Ok(value)
                });
            let result=match (result,active.as_ref().map(|active|active.contexts.restore(py)).unwrap_or(Ok(()))) {
                (Err(initial),Err(cleanup))=>Err(dispatch_cleanup_error(py,initial,cleanup,"dispatch context restore")),
                (Ok(_),Err(error))=>Err(error),(value,Ok(()))=>value,
            };
            drop(active);
            if let Some(completed)=completed {completed.resolve(result.as_ref().map(|_|()).map_err(|error|error.clone_ref(py)));}
            resolve.resolve(result);
        })).map_err(|_| "Python dispatch port closed during submission".to_owned())?;
        Ok(DispatchedCall {result, completion:Some(completion), cancellation})
    }
}

fn unconfirmed_error(py:Python<'_>,message:&str)->PyErr {
    py.import("omni_flow.utils.native_runtime.errors").and_then(|module|module.getattr("EngineTerminalUnconfirmed"))
        .and_then(|class|class.call1((message,))).map(PyErr::from_value).unwrap_or_else(|error|error)
}
fn register_completion(py:Python<'_>,value:&Py<PyAny>,completion:&Py<AsyncCompletion>,strict:bool)->PyResult<()> {
    let future=py.import("_asyncio")?.getattr("Future")?;
    if value.bind(py).is_instance(&future)? {
        // Invoke the actual builtin implementation, so a Task subclass cannot
        // reject registration after it already started business/finally work.
        future.getattr("add_done_callback")?.call1((value,completion))?;Ok(())
    } else if strict {
        Err(unconfirmed_error(py,"raw dispatch async results require an actual asyncio.Future or Task"))
    } else {value.call_method1(py,"add_done_callback",(completion,)).map(|_|())}
}
fn merge_adaptation_errors(py:Python<'_>,initial:Option<PyErr>,cleanup:Option<PyErr>)->Option<PyErr> {
    match (initial,cleanup) {(Some(initial),Some(cleanup))=>Some(dispatch_cleanup_error(py,initial,cleanup,"callback adaptation")),(Some(error),None)|(None,Some(error))=>Some(error),(None,None)=>None}
}
fn dispatch_cleanup_error(py:Python<'_>,initial:PyErr,cleanup:PyErr,phase:&str)->PyErr {
    crate::bindings::errors::cleanup_failure(py,initial,cleanup,phase)
}
fn combine_dispatch_errors(py:Python<'_>,initial:PyResult<()>,cleanup:PyResult<()>,phase:&str)->PyResult<()> {
    match (initial,cleanup) {
        (Err(initial),Err(cleanup))=>Err(dispatch_cleanup_error(py,initial,cleanup,phase)),
        (Err(error),Ok(()))|(Ok(()),Err(error))=>Err(error),(Ok(()),Ok(()))=>Ok(()),
    }
}
// Used only if a custom owner loop rejected both unregister and rearm. The
// notification belongs to the same close Future/receipt and same bound loop;
// there is no replacement dispatcher, executor, or activity registry.
#[pyclass(frozen)]
struct CloseNotification {pid:u32,job:Mutex<Option<Job>>}
#[pymethods]
impl CloseNotification {
    fn __call__(&self,py:Python<'_>) {if self.pid!=std::process::id() {return;}let job=self.job.lock().unwrap().take();if let Some(job)=job {job(py);}}
}
impl Drop for CloseNotification {
    fn drop(&mut self) {if self.pid!=std::process::id() {std::mem::forget(self.job.get_mut().unwrap_or_else(|e|e.into_inner()).take());}}
}
#[pyclass(frozen, module="omni_flow.utils.native_runtime")]
pub struct NativeDispatchPort {
    pid: u32,
    loop_identity: usize,
    active: Arc<ActiveCalls>,
    port: Mutex<Option<CompletionPort<Job>>>,
    reader_restore_failed:AtomicBool,
}
impl NativeDispatchPort {
    /// A closed caller loop has already removed its readers. Retire only an
    /// actually idle port; a closed loop never proves outstanding IO drained.
    pub fn retire_closed_idle(&self,py:Python<'_>,event_loop:&Py<PyAny>)->PyResult<bool> {
        self.check_pid()?;
        if event_loop.as_ptr() as usize!=self.loop_identity {
            return Err(PyRuntimeError::new_err("Python dispatch belongs to another event loop"));
        }
        if !event_loop.call_method0(py,"is_closed")?.is_truthy(py)? {return Ok(false);}
        {
            let mut state=self.active.state.lock().unwrap();
            if !state.calls.is_empty() || state.close_running {
                return Err(PyRuntimeError::new_err("closed business loop retains unconfirmed active work"));
            }
            state.accepting=false;
            state.close_result=Some(Ok(()));
        }
        self.dispose_fd();
        Ok(true)
    }
    /// Deferred native close for a component shutdown plan. The only Python
    /// work is unregistering the existing FD on its owner loop and delivering
    /// cancellation; the native active-call ledger owns the physical join.
    pub fn close_action(py:Python<'_>,port:Py<Self>,event_loop:Py<PyAny>)->PyResult<crate::close_service::Close> {
        if event_loop.as_ptr() as usize!=port.borrow(py).loop_identity {
            return Err(PyRuntimeError::new_err("Python dispatch belongs to another event loop"));
        }
        let active=port.borrow(py).active.clone();
        let port=Arc::new(port);let event_loop=Arc::new(event_loop);
        Ok(Arc::new(move || {
            let port=port.clone();let event_loop=event_loop.clone();let active=active.clone();
            Box::pin(async move {
                let (owner,receipt)=active.claim_close()?;
                if owner {
                    let complete=active.clone();let owner_active=active.clone();
                    let closing=async move {
                        let stop=crate::bindings::python::with_python(|py|->PyResult<_> {
                            if port.borrow(py).fileno()?<0 {return Ok(None);}
                            let owner_port=port.clone();
                            Ok(Some(Self::notify_close(py,&port,&event_loop,move |py|owner_port.borrow(py).stop_calls(py))?))
                        }).map_err(|e|e.to_string())?;
                        let stopped=match stop {Some(call)=>call.await.ok_or("dispatch stop notification stopped").map_err(str::to_string)
                            .and_then(|value|value.map_err(|e|e.to_string())),None=>Ok(())};
                        // Keep the original FD registered until every admitted
                        // job (including one not yet queued) has retired.
                        crate::bindings::python::with_python(|py|owner_active.ensure_confirmed(py)).map_err(|error|error.to_string())?;
                        owner_active.drained().await.ok_or("dispatch physical close owner stopped")?;
                        let remove=crate::bindings::python::with_python(|py|->PyResult<_> {
                            if port.borrow(py).fileno()?<0 {return Ok(None);}
                            let owner_port=port.clone();let owner_loop=event_loop.clone();
                            Ok(Some(Self::notify_close(py,&port,&event_loop,move |py| {
                                let port=owner_port;let event_loop=owner_loop;
                                let fd=port.borrow(py).fileno()?;
                                if fd<0 {return Ok(());}
                                match event_loop.call_method1(py,"remove_reader",(fd,)) {
                                    Ok(_)=>{port.borrow(py).dispose_fd();Ok(())},
                                    Err(initial)=>{
                                        // A custom loop can remove then raise.
                                        // Rearm this exact still-open FD before
                                        // returning failure so retry has an
                                        // original-owner delivery path.
                                        let rearm=(||->PyResult<()> {
                                            let empty=py.import("contextvars")?.getattr("Context")?.call0()?;
                                            empty.call_method1("run",(event_loop.bind(py).getattr("add_reader")?,fd,port.bind(py).getattr("drain")?))?;Ok(())
                                        })();
                                        port.borrow(py).reader_restore_failed.store(rearm.is_err(),Ordering::Release);
                                        match rearm {Ok(())=>Err(initial),Err(error)=>Err(dispatch_cleanup_error(py,initial,error,"dispatch reader rearm"))}
                                    }
                                }
                            })?))
                        }).map_err(|e|e.to_string())?;
                        let removed=match remove {Some(call)=>call.await.ok_or("dispatch remove notification stopped").map_err(str::to_string)
                            .and_then(|value|value.map_err(|e|e.to_string())),None=>Ok(())};
                        match (stopped,removed) {(Ok(()),result)|(result,Ok(()))=>result,
                            (Err(first),Err(second))=>Err(format!("{first}; dispatch unregister failed: {second}"))}
                    };
                    if let Err(error)=crate::task::submit_owned(async move {
                        let result=crate::task::catch_unwind(closing).await
                            .unwrap_or_else(|_|Err("dispatch physical close unwound".into()));
                        complete.complete_close(result);
                    }) {active.complete_close(Err(error.into()));}
                }
                receipt.await.ok_or("dispatch close receipt owner stopped")?

            })
        }))
    }
    fn notify_close<F>(py:Python<'_>,port:&Arc<Py<Self>>,event_loop:&Arc<Py<PyAny>>,callback:F)->PyResult<Promise<PyResult<()>>>
    where F:for<'py> FnOnce(Python<'py>)->PyResult<()>+Send+'static {
        let (ready,result)=promise();let loop_identity=event_loop.as_ptr() as usize;
        let job:Job=Box::new(move |py| {
            let value=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if py.import("asyncio")?.call_method0("get_running_loop")?.as_ptr() as usize!=loop_identity {
                    return Err(PyRuntimeError::new_err("Python close notification belongs to another event loop"));
                }
                callback(py)
            }))
                .unwrap_or_else(|_|Err(PyRuntimeError::new_err("Python close notification panicked")));
            py.without_gil(move ||ready.resolve(value));
        });
        let missing=port.borrow(py).reader_restore_failed.load(Ordering::Acquire);
        if missing {
            let notice=Py::new(py,CloseNotification {pid:std::process::id(),job:Mutex::new(Some(job))})?;
            let kwargs=pyo3::types::PyDict::new(py);
            kwargs.set_item("context",py.import("contextvars")?.getattr("Context")?.call0()?)?;
            event_loop.call_method(py,"call_soon_threadsafe",(notice,),Some(&kwargs))?;
        } else {
            let sender=port.borrow(py).sender()?;
            let ticket=sender.sender.reserve().map_err(|e|PyRuntimeError::new_err(format!("Python close notification: {e:?}")))?;
            ticket.complete(job).map_err(|_|PyRuntimeError::new_err("Python close notification port closed"))?;
        }
        Ok(result)
    }
    /// Install the existing native port directly on its actual caller loop.
    /// This is FD adaptation only; accepted work still uses ActiveCalls.
    pub fn install_on_owner(py:Python<'_>, event_loop:Py<PyAny>)->PyResult<Py<Self>> {
        let running=py.import("asyncio")?.call_method0("get_running_loop")?;
        if running.as_ptr()!=event_loop.as_ptr() {
            return Err(PyRuntimeError::new_err("Python dispatch requires its running owner loop"));
        }
        let port=Py::new(py,Self::new(event_loop.bind(py),8192)?)?;
        let fd=port.borrow(py).fileno()?;
        // Framework FD delivery never inherits a caller's business context.
        // Each business binding captures and restores its own Context below.
        let installed=(||->PyResult<()> {
            let empty=py.import("contextvars")?.getattr("Context")?.call0()?;
            empty.call_method1("run",(event_loop.bind(py).getattr("add_reader")?,fd,port.bind(py).getattr("drain")?))?;
            // add_reader is an owner-loop adaptation call and can reenter user
            // loop code. Validate its actual port before accepting any body.
            port.borrow(py).sender()?;
            Ok(())
        })();
        if let Err(initial)=installed {
            // Use the exact installed FD even if reentrant loop code closed the
            // port. Neither a failed unregister nor close hides the other error.
            let removed=event_loop.call_method1(py,"remove_reader",(fd,)).map(|_|());
            let closed=port.borrow(py).close(py);
            let cleanup=combine_dispatch_errors(py,removed,closed,"dispatch port close");
            return Err(match cleanup {Ok(())=>initial,Err(cleanup)=>dispatch_cleanup_error(py,initial,cleanup,"dispatch installation rollback")});
        }
        Ok(port)
    }
    /// Roll back only a new binding whose native body was never accepted.
    /// The caller proves pre_poll was not entered; no business Future exists.
    pub fn abort_unstarted(py:Python<'_>,port:&Py<Self>,event_loop:&Py<PyAny>)->PyResult<()> {
        let running=py.import("asyncio")?.call_method0("get_running_loop")?;
        if running.as_ptr()!=event_loop.as_ptr() || port.borrow(py).loop_identity!=event_loop.as_ptr() as usize {
            return Err(PyRuntimeError::new_err("Python dispatch rollback requires its owner loop"));
        }
        port.borrow(py).check_pid()?;
        if !port.borrow(py).active.state.lock().unwrap().calls.is_empty() {
            return Err(PyRuntimeError::new_err("accepted Python dispatch requires physical close"));
        }
        let fd=port.borrow(py).fileno()?;
        let removed=if fd>=0 {event_loop.call_method1(py,"remove_reader",(fd,)).map(|_|())}else{Ok(())};
        let closed=port.borrow(py).close(py);
        combine_dispatch_errors(py,removed,closed,"dispatch port close")
    }
    pub fn owns_sender(&self,sender:&DispatchSender)->PyResult<bool> {
        self.check_pid()?;Ok(Arc::ptr_eq(&self.active,&sender.active))
    }
    fn dispose_fd(&self) {let port=self.port.lock().unwrap().take();drop(port);}
    fn stop_calls(&self,py:Python<'_>)->PyResult<()> {
        let targets=self.active.stop();let mut failure=None;
        for target in targets {
            let target=target.lock().unwrap().clone();
            if let Some(target)=target {if let Err(error)=target.call_method0(py,"cancel") {
                if failure.is_none() {failure=Some(error);}
            }}
        }
        match failure {Some(error)=>Err(error),None=>Ok(())}
    }
    fn check_pid(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err("Python dispatch port inherited across fork"));
        }
        Ok(())
    }
    pub fn sender(&self) -> PyResult<DispatchSender> {
        self.check_pid()?;
        Ok(DispatchSender {active:self.active.clone(),sender: self.port.lock().unwrap().as_ref()
            .ok_or_else(||PyRuntimeError::new_err("Python dispatch port closed"))?.submitter()})
    }
}
#[pymethods]
impl NativeDispatchPort {
    #[new]
    #[pyo3(signature=(event_loop,capacity=8192))]
    fn new(event_loop: &Bound<'_, PyAny>, capacity: usize) -> PyResult<Self> {
        if event_loop.is_none() { return Err(PyRuntimeError::new_err("Python dispatch requires an owner loop")); }
        Ok(Self {pid:std::process::id(),loop_identity:event_loop.as_ptr() as usize,
            active:Arc::default(),port:Mutex::new(Some(CompletionPort::new(capacity)?)),reader_restore_failed:AtomicBool::new(false)})
    }
    pub(crate) fn ensure_external_close(&self,py:Python<'_>)->PyResult<()> {
        self.check_pid()?;scope::ensure_external(py,&self.active)
    }
    fn ensure_confirmed_close(&self,py:Python<'_>)->PyResult<()> {self.check_pid()?;self.active.ensure_confirmed(py)}
    fn fileno(&self)->PyResult<i32> {
        self.check_pid()?;
        Ok(self.port.lock().unwrap().as_ref().map_or(-1,AsRawFd::as_raw_fd))
    }
    fn drain(&self,py:Python<'_>)->PyResult<()> {
        self.check_pid()?;
        let current=py.import("asyncio")?.call_method0("get_running_loop")?;
        if current.as_ptr() as usize != self.loop_identity {
            return Err(PyRuntimeError::new_err("Python dispatch belongs to another event loop"));
        }
        let jobs=match self.port.lock().unwrap().as_mut() {
            Some(port)=>port.drain_limit(64)?,None=>return Ok(()),
        };
        for job in jobs {job(py);}
        Ok(())
    }
    fn close(&self,py:Python<'_>)->PyResult<()> {
        self.ensure_external_close(py)?;
        let result=self.stop_calls(py);
        if let Err(unconfirmed)=self.active.ensure_confirmed(py) {
            return combine_dispatch_errors(py,Err(unconfirmed),result,"dispatch cancellation");
        }
        // Raw close is used only after the caller unregisters the owner FD.
        // Drop closures and Python references outside the port lock.
        self.dispose_fd();result
    }
    /// Observe the original port's physical close on the caller's loop. The
    /// close action still unregisters and cancels on its existing owner loop.
    fn close_owned_async(slf:Py<Self>,py:Python<'_>,event_loop:Py<PyAny>,
        port:&crate::bindings::future::NativeCompletionPort,owner_loop:Py<PyAny>)->PyResult<Py<PyAny>> {
        slf.borrow(py).ensure_external_close(py)?;
        slf.borrow(py).active.ensure_confirmed(py)?;
        if owner_loop.call_method0(py,"is_closed")?.is_truthy(py)? {
            return Err(PyRuntimeError::new_err("close the Python dispatcher before closing its owner loop"));
        }
        let close=Self::close_action(py,slf,owner_loop)?;
        crate::bindings::future::bound_cancellable_owned_future_to_python(py,event_loop,port,
            async move {crate::task::catch_unwind(async {close().await}).await
                .unwrap_or_else(|_|Err("dispatch physical close unwound".into()))},
            |(),py|Ok(py.None()),PyRuntimeError::new_err,||Ok(()),Arc::new(||{}))
    }
    fn close_async(slf:Py<Self>,py:Python<'_>,event_loop:Py<PyAny>,port:&crate::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        slf.borrow(py).ensure_external_close(py)?;
        slf.borrow(py).active.ensure_confirmed(py)?;
        if event_loop.as_ptr() as usize!=slf.borrow(py).loop_identity {
            return Err(PyRuntimeError::new_err("Python dispatch belongs to another event loop"));
        }
        let active=slf.borrow(py).active.clone();
        let failure=Arc::new(Mutex::new(None));let close_failure=failure.clone();
        crate::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                active.drained().await.ok_or_else(||PyRuntimeError::new_err("dispatch drain owner stopped"))?;
                match failure.lock().unwrap().take() {Some(error)=>Err(error),None=>Ok(())}
            },
            |(),py|Ok(py.None()),|error|error,
            move ||{
                // A user cancel hook may reject cancellation. Preserve that
                // error, but still join every accepted Python finally first.
                let error=crate::bindings::python::with_python(|py|slf.borrow(py).close(py)).err();
                *close_failure.lock().unwrap()=error;
                Ok(())
            })
    }
}

impl Drop for NativeDispatchPort {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            std::mem::forget(self.active.clone());
            // CompletionPort's fork-aware Drop only closes the child reader.
            let port=self.port.get_mut().unwrap_or_else(|error|error.into_inner()).take();
            drop(port);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn callback_and_scope_restore_failures_preserve_both_actual_exception_objects() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let calls=py.import("omni_flow.utils.native_runtime.calls").unwrap();
            let original_variable=calls.getattr("_native_dispatch_activity").unwrap().unbind();
            let locals=pyo3::types::PyDict::new(py);
            locals.set_item("original_variable",original_variable.bind(py)).unwrap();
            py.run(c"import threading\nthread_id=threading.get_ident()\ninitial=ValueError('actual callback failure')\ncleanup=RuntimeError('actual scope reset failure')\nclass Variable:\n def get(self):return original_variable.get()\n def set(self,value):return original_variable.set(value)\n def reset(self,token):\n  original_variable.reset(token)\n  if threading.get_ident()==thread_id:raise cleanup\nvariable=Variable()",Some(&locals),Some(&locals)).unwrap();
            calls.setattr("_native_dispatch_activity",locals.get_item("variable").unwrap().unwrap()).unwrap();
            let initial=locals.get_item("initial").unwrap().unwrap().unbind();
            let cleanup=locals.get_item("cleanup").unwrap().unwrap();
            let thrown=initial.clone_ref(py);
            let mut port=CompletionPort::<Job>::new(1).unwrap();
            let sender=DispatchSender {sender:port.submitter(),active:Arc::default()};
            let observer=sender.call_value::<_,()>(move |py|Err(PyErr::from_value(thrown.into_bound(py)))).unwrap();
            for job in port.drain().unwrap() {job(py);}
            calls.setattr("_native_dispatch_activity",original_variable).unwrap();
            let error=observer.blocking_wait().unwrap().unwrap_err();
            let cause=error.cause(py).unwrap();
            let exceptions=cause.value(py).getattr("exceptions").unwrap();
            assert!(exceptions.get_item(0).unwrap().is(initial.bind(py)));
            assert!(exceptions.get_item(1).unwrap().is(&cleanup));
            assert!(sender.active.drained().blocking_wait().is_some());
            port.close();
        });
    }
    #[test]
    fn typed_adaptation_enqueues_without_gil_and_closes_without_running_python() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let mut port=CompletionPort::<Job>::new(1).unwrap();
            let sender=DispatchSender {sender:port.submitter(),active:Arc::default()};
            let other=sender.clone();
            let observer=std::thread::spawn(move ||other.call_value(|py| {
                assert_ne!(unsafe {pyo3::ffi::PyGILState_Check()},0);
                py.eval(c"21 * 2",None,None)?.extract::<u64>()
            }).unwrap()).join().unwrap();
            for job in port.drain().unwrap() {job(py);}
            assert_eq!(observer.blocking_wait().unwrap().unwrap(),42);
            let discarded=sender.call_value::<_,()>(|_|panic!("closed adaptation ran")).unwrap();
            port.close();assert!(discarded.blocking_wait().is_none());
            assert!(sender.active.drained().blocking_wait().is_some());
        });
    }
    #[test]
    fn producer_needs_no_gil_and_cancellation_has_reserved_capacity() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let mut port=CompletionPort::<Job>::new(2).unwrap();
            let sender=DispatchSender {sender:port.submitter(),active:Arc::default()};
            // Joining while this thread owns the GIL proves enqueue/cancel
            // cannot attach Python on the producing native thread.
            let call=std::thread::spawn(move || {
                let call=sender.call(|py| Ok(py.import("asyncio")?
                    .call_method0("new_event_loop")?.call_method0("create_future")?.unbind())).unwrap();
                assert!(sender.call(|py| Ok(py.None())).is_err());
                call.cancellation.cancel();
                call.cancellation.cancel();
                call
            }).join().unwrap();
            for job in port.drain().unwrap() {job(py);}
            let target=call.result.blocking_wait().unwrap().unwrap();
            assert!(target.call_method0(py,"cancelled").unwrap().extract::<bool>(py).unwrap());
            let event_loop=target.call_method0(py,"get_loop").unwrap();
            event_loop.call_method1(py,"run_until_complete",(py.import("asyncio").unwrap().call_method1("sleep",(0,)).unwrap(),)).unwrap();
            event_loop.call_method0(py,"close").unwrap();
            drop(call.cancellation);
            let sender=DispatchSender {sender:port.submitter(),active:Arc::default()};
            assert!(sender.call(|py|Ok(py.None())).is_ok());
        });
    }
    #[test]
    fn unpolled_observer_drop_cancels_without_gil_on_owner() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let mut port = CompletionPort::<Job>::new(2).unwrap();
            let sender = DispatchSender { sender: port.submitter(),active:Arc::default() };
            let target = Arc::new(py.import("concurrent.futures").unwrap()
                .getattr("Future").unwrap().call0().unwrap().unbind());
            let task = target.clone();
            std::thread::spawn(move || {
                let observer = sender.call_async(move |py| Ok(task.clone_ref(py)),
                    |_, result| result.map(|_| ())).unwrap().cancel_on_drop();
                // No poll and no Python attachment on this thread.
                drop(observer);
            }).join().unwrap();
            assert!(!target.call_method0(py, "cancelled").unwrap().extract::<bool>(py).unwrap());
            for job in port.drain().unwrap() { job(py); }
            assert!(target.call_method0(py, "cancelled").unwrap().extract::<bool>(py).unwrap());
        });
    }
    #[test]
    fn closing_before_invocation_wakes_observer_without_running_business() {
        let mut port=CompletionPort::<Job>::new(2).unwrap();
        let sender=DispatchSender {sender:port.submitter(),active:Arc::default()};
        let call=sender.call(|_|panic!("closed port must not invoke business")).unwrap();
        port.close();
        assert!(call.result.blocking_wait().is_none());
        call.cancellation.cancel();
        assert!(sender.call(|py|Ok(py.None())).is_err());
    }
    #[test]
    fn admission_failure_releases_both_reservations() {
        let mut port=CompletionPort::<Job>::new(3).unwrap();
        let sender=DispatchSender {sender:port.submitter(),active:Arc::default()};
        let call=sender.call(|py|Ok(py.None())).unwrap();
        for _ in 0..100 {
            assert!(sender.call(|py|Ok(py.None())).is_err());
        }
        drop(call);
        // The accepted call still owns one execution slot; its cancellation
        // reservation was released. Exactly two slots are available again.
        assert!(sender.call(|py|Ok(py.None())).is_ok());
        port.close();
    }
}

#[cfg(test)]
mod async_tests {
    use super::*;
    #[test]
    fn async_result_conversion_and_cancellation_run_on_owner_loop() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let owner=std::thread::current().id();
            let asyncio=py.import("asyncio").unwrap();
            let event_loop=asyncio.call_method0("new_event_loop").unwrap();
            for cancelled in [false,true] {
                let mut port=CompletionPort::<Job>::new(2).unwrap();
                let sender=DispatchSender {sender:port.submitter(),active:Arc::default()};
                let event_loop_owned=event_loop.clone().unbind();
                let call=sender.call_async(move |py| {
                    let future=event_loop_owned.call_method0(py,"create_future")?;
                    if !cancelled {future.call_method1(py,"set_result",(17,))?;}
                    Ok(future)
                },move |py,result| {
                    assert_eq!(std::thread::current().id(),owner);
                    result.and_then(|value|value.extract::<i32>(py)).map_err(|e|e.to_string())
                }).unwrap();
                if cancelled {call.cancellation.cancel();}
                for job in port.drain().unwrap() {job(py);}
                assert!(!call.result.is_ready());
                event_loop.call_method1("run_until_complete",(asyncio.call_method1("sleep",(0,)).unwrap(),)).unwrap();
                let result=call.result.blocking_wait().unwrap();
                if cancelled {assert!(result.is_err());} else {assert_eq!(result.unwrap(),17);}
                assert!(call.cancellation.target.lock().unwrap().is_none());
            }
            event_loop.call_method0("close").unwrap();
        });
    }
}

#[cfg(test)]
mod close_receipt_tests {
    use super::*;
    #[test]
    fn close_observers_share_one_port_receipt_and_preserve_failure() {
        let active=ActiveCalls::default();
        let (first,a)=active.claim_close().unwrap();let (second,b)=active.claim_close().unwrap();
        assert!(first);assert!(!second);
        active.complete_close(Err("cancel hook rejected after finally".into()));
        assert_eq!(crate::task::block_on(a).unwrap().unwrap_err(),"cancel hook rejected after finally");
        assert_eq!(crate::task::block_on(b).unwrap().unwrap_err(),"cancel hook rejected after finally");
        let (retry,receipt)=active.claim_close().unwrap();assert!(retry);
        active.complete_close(Ok(()));
        crate::task::block_on(receipt).unwrap().unwrap();
        let (again,receipt)=active.claim_close().unwrap();assert!(!again);
        crate::task::block_on(receipt).unwrap().unwrap();
    }
}
