//! Component numerical domains over the shared business Executor implementation.
//! Tickets and CompletionPort remain the only result/cancellation authority.
use super::{BusinessSession,QueuedCompute,Owner,State,Phase};
use super::super::{business::Executor,future::NativeCompletionPort};
use pyo3::{prelude::*,exceptions::PyRuntimeError,types::PyTuple};
use std::sync::{Arc,Mutex,Condvar};

fn ticket(payload:Py<PyAny>,business:BusinessSession)->QueuedCompute {
    QueuedCompute {owner:Arc::new(Owner {pid:std::process::id(),state:Mutex::new(State {
        phase:Phase::Queued,payload:Some(payload),cleanup:None,result:None,waiters:vec![],cancelled:false,succeeded:false,
    }),changed:Condvar::new(),business})}
}
#[derive(Clone)]
#[pyclass(name="NativeComputeExecutor",module="omni_flow.utils.native_runtime")]
pub struct ComputeExecutor {
    pid:u32,
    quarantined:Arc<std::sync::atomic::AtomicBool>,
    executor:Arc<Executor>,
    business:BusinessSession,
    close:Arc<Mutex<Option<crate::io::receipt::Receipt<Result<(),String>>>>>,
    admitted:Arc<Mutex<Vec<std::sync::Weak<Owner>>>>,
}
impl ComputeExecutor {
    fn check(&self)->PyResult<()> {
        if self.pid!=std::process::id(){Err(PyRuntimeError::new_err("compute executor inherited across fork"))}else{Ok(())}
    }
}
#[pymethods]
impl ComputeExecutor {
    #[new]
    fn new(py:Python<'_>,max_workers:usize)->PyResult<Self> {
        let business=BusinessSession::new(py)?;
        Ok(Self {pid:std::process::id(),quarantined:Arc::new(std::sync::atomic::AtomicBool::new(false)),executor:Arc::new(Executor::with_workers(max_workers).map_err(PyRuntimeError::new_err)?),business,close:Arc::new(Mutex::new(None)),admitted:Arc::new(Mutex::new(vec![]))})
    }
    fn submit(&self,py:Python<'_>,callback:Py<PyAny>,args:Py<PyTuple>)->PyResult<QueuedCompute> {
        self.check()?;
        let context=py.import("contextvars")?.call_method0("copy_context")?.unbind();
        let payload=PyTuple::new(py,[callback.into_any(),args.into_any(),context])?.into_any().unbind();
        let _admission=self.close.lock().unwrap();
        if self.executor.is_sealed(){return Err(PyRuntimeError::new_err("compute admission is closed"));}
        let work=ticket(payload,self.business.clone());let pending=work.clone();
        {let mut admitted=self.admitted.lock().unwrap();admitted.retain(|item|item.strong_count()>0);admitted.push(Arc::downgrade(&work.owner));}
        let quarantined=self.quarantined.clone();let domain=self.executor.clone();
        let accepted=self.executor.submit_shared(Box::new(move |py| {
            if quarantined.load(std::sync::atomic::Ordering::Acquire) {
                let _=pending.reject(py,PyRuntimeError::new_err("compute domain completion is unconfirmed").into_value(py).into_any());return;
            }
            match pending.claim() {
                Ok(true)=>{},Ok(false)=>return,Err(_)=>return,
            }
            let result=(|| {
                let payload=pending.payload(py)?;
                let parts=payload.bind(py).downcast::<PyTuple>()?;
                let callback=parts.get_item(0)?;let args=parts.get_item(1)?;let context=parts.get_item(2)?;
                let mut call=vec![callback.unbind()];call.extend(args.downcast::<PyTuple>()?.iter().map(Bound::unbind));
                let result=context.call_method1("run",PyTuple::new(py,call)?)?;
                if py.import("inspect")?.call_method1("isawaitable",(&result,))?.is_truthy()? {
                    if py.import("inspect")?.call_method1("iscoroutine",(&result,))?.is_truthy()? {let _=result.call_method0("close");}
                    return Err(PyRuntimeError::new_err("compute executor requires a synchronous numerical callback"));
                }
                Ok(result.unbind())
            })();
            match result {Ok(value)=>{let _=pending.complete(py,Some(value),None);},Err(error)=>{
                let unknown=py.import("omni_flow.utils.native_runtime.errors").and_then(|m|m.getattr("EngineTerminalUnconfirmed"))
                    .is_ok_and(|kind|error.matches(py,&kind).unwrap_or(false));
                let value=error.into_value(py).into_any();
                if unknown {
                    quarantined.store(true,std::sync::atomic::Ordering::Release);domain.seal();
                    // Preserve the numerical output attached to this error as
                    // well as all original inputs when its fence is unknown.
                    let _=pending.quarantine(py,value.clone_ref(py));
                    // The exception also retains a computed output whose fence
                    // failed. Retain it without Python allocation under a lock.
                    std::mem::forget(value);
                }else{let _=pending.complete(py,None,Some(value));}
            }}
        }));
        drop(_admission);
        if let Err(error)=accepted {work.reject(py,error.into_value(py).into_any())?;}
        Ok(work)
    }
    fn is_sealed(&self)->PyResult<bool> {self.check()?;Ok(self.executor.is_sealed())}
    fn seal(&self)->PyResult<()> {self.check()?;let _admission=self.close.lock().unwrap();self.executor.seal();Ok(())}
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        super::super::future::bound_owned_future_to_python(py,event_loop,port,async move {
            owner.drain().await.map_err(PyRuntimeError::new_err)
        },|(),py|Ok(py.None()),|error:PyErr|error,||Ok(()))
    }
}
impl ComputeExecutor {
    pub fn quiesce(&self)->Result<(),String> {
        if self.pid!=std::process::id(){return Err("compute executor inherited across fork".into());}
        let _admission=self.close.lock().unwrap();self.executor.seal();Ok(())
    }
    pub async fn drain(&self)->Result<(),String> {
        if self.pid!=std::process::id(){return Err("compute executor inherited across fork".into());}
        let receipt={let mut close=self.close.lock().unwrap();
            if let Some(receipt)=close.as_ref(){receipt.clone()}else{
                self.executor.seal();
                let owner=self.executor.clone();let quarantined=self.quarantined.clone();
                let admitted=self.admitted.lock().unwrap().drain(..).filter_map(|item|item.upgrade()).collect::<Vec<_>>();
                let (complete,pending)=crate::promise::promise();
                let receipt=crate::io::receipt::Receipt::new(pending);
                // Cache ownership BEFORE submitting the native join. If IO or
                // task admission fails, every retry observes that same failure.
                *close=Some(receipt.clone());
                match crate::io::submit_blocking(move || owner.join_native()) {
                    Err(error)=>{complete.resolve(Err(error.to_string()));},
                    Ok(completion)=>{
                        let pending=crate::task::submit_owned(async move {
                            let mut failure=None;
                            for owner in admitted {
                                if owner.waiter().await.is_none(){failure=Some("compute disposal receipt lost".to_string());}
                            }
                            let joined=completion.await.unwrap_or_else(||Err("compute physical join receipt lost".into()));
                            let result=joined.and_then(|()| {
                                if let Some(error)=failure {return Err(error);}
                                if quarantined.load(std::sync::atomic::Ordering::Acquire) {return Err("compute physical completion is unconfirmed".into());}
                                Ok(())
                            });
                            complete.resolve(result);
                        });
                        // submit_owned retains accepted work independently of
                        // its observer. A rejected producer leaves a permanent
                        // missing-receipt error, never a fabricated completion.
                        drop(pending);
                    }
                }
                receipt
            }
        };
        receipt.observe(true).await.map_err(|e|e.to_string())?.ok_or_else(||"compute close outcome lost".to_string())?
    }
}

#[derive(Clone)]
#[pyclass(name="NativeComputeCapacity",module="omni_flow.utils.native_runtime")]
pub struct ComputeCapacity {pid:u32,slots:Arc<crate::io::Semaphore>}
impl ComputeCapacity {
    pub fn quiesce(&self) {self.slots.close();}
}
#[pyclass(name="NativeComputePermit",module="omni_flow.utils.native_runtime")]
struct ComputePermit {permit:Mutex<Option<crate::io::OwnedSemaphorePermit>>}
#[pymethods]
impl ComputePermit {fn release(&self) {self.permit.lock().unwrap().take();}}
#[pymethods]
impl ComputeCapacity {
    #[new]
    fn new(capacity:usize)->PyResult<Self> {
        if capacity==0 || capacity>crate::io::Semaphore::MAX_PERMITS {return Err(PyRuntimeError::new_err("invalid compute capacity"));}
        Ok(Self{pid:std::process::id(),slots:Arc::new(crate::io::Semaphore::new(capacity))})
    }
    fn close(&self)->PyResult<()> {
        if self.pid!=std::process::id(){return Err(PyRuntimeError::new_err("compute capacity inherited across fork"));}
        self.quiesce();Ok(())
    }
    fn is_closed(&self)->bool {self.slots.is_closed()}
    fn acquire_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        if self.pid!=std::process::id(){return Err(PyRuntimeError::new_err("compute capacity inherited across fork"));}
        let slots=self.slots.clone();
        super::super::future::bound_future_to_python(py,event_loop,port,async move {
            slots.acquire_owned().await.map_err(|_|"compute capacity is closed".to_string())
        },|permit,py|Ok(Py::new(py,ComputePermit{permit:Mutex::new(Some(permit))})?.into_any()),PyRuntimeError::new_err,||Ok(()))
    }
}

// Startup failures may abandon a domain before RoleClose can be registered.
// Retire its original native threads without blocking the Python owner loop.
// Request-time completion still goes through the explicit drain receipt.
impl Drop for ComputeExecutor {
    fn drop(&mut self) {
        if self.pid!=std::process::id() {
            std::mem::forget(self.executor.clone());
            std::mem::forget(self.business.clone());
            std::mem::forget(self.close.clone());
            std::mem::forget(self.admitted.clone());
            return;
        }
        if Arc::strong_count(&self.close)==1 && self.close.lock().unwrap().is_none() {
            self.executor.seal();
            let owner=self.executor.clone();
            let _=crate::io::submit_blocking(move || owner.join_native());
        }
    }
}
