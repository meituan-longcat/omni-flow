//! Compute-owned native admission, worker drain and numerical teardown.
use pyo3::{prelude::*,exceptions::PyRuntimeError};
use std::sync::{Mutex,atomic::{AtomicBool,Ordering}};
use omni_native_runtime::{bindings::{business::PinnedWorker,dispatch_abi::Observer,callback_scope::ImportedOwner,close_participant::{self,Participant}},close_service::Close};
use omni_native_runtime::bindings::queued_compute::{ComputeExecutor,ComputeCapacity};
use std::collections::HashMap;
use std::sync::Arc;

struct ComputeClose {
    worker:PinnedWorker,
    context:Mutex<Option<Context>>,
    sealed:AtomicBool,
    hook_done:AtomicBool,
    drained:AtomicBool,
    hook_running:std::sync::atomic::AtomicBool,
    executors:Vec<ComputeExecutor>,
    hook:Arc<Py<PyAny>>,
    unverified_close_result:std::sync::Mutex<Option<Arc<Py<PyAny>>>>,
    adapter:Arc<Py<PyAny>>,
    tasks:Mutex<HashMap<usize,Arc<Py<PyAny>>>>,
    capacity:Option<ComputeCapacity>,
    task_source:Option<Arc<Py<PyAny>>>,
}
// One invocation's weak metadata expires when that exact body exits. An
// inherited context from a failed attempt cannot become live on a later retry.
struct HookCallback {stage:std::sync::Weak<ComputeClose>}
#[derive(Clone)]
struct Context {observer:Arc<Observer>,event_loop:Arc<Py<PyAny>>,callback_owner:Arc<ImportedOwner>}
fn message(error:PyErr)->String {error.to_string()}
impl ComputeClose {
    fn new(py:Python<'_>,executors:Vec<Py<PyAny>>,hook:Py<PyAny>,adapter:Py<PyAny>,pipeline:Option<Py<PyAny>>)->PyResult<Arc<Self>> {
        let mut original=Vec::new();
        for executor in executors {
            if executor.is_none(py){continue;}
            original.push(executor.bind(py).extract::<PyRef<'_,ComputeExecutor>>()?.clone());
        }
        if original.is_empty() {return Err(PyRuntimeError::new_err("encoder compute close has no original executors"));}
        if !hook.bind(py).is_callable() {return Err(PyRuntimeError::new_err("encoder close hook must be callable"));}
        if py.import("inspect")?.call_method1("iscoroutinefunction",(hook.bind(py),))?.is_truthy()? {
            return Err(PyRuntimeError::new_err("encoder close is a synchronous numerical teardown boundary; async business cleanup requires the explicit async Role shutdown hook"));
        }
        for name in ["activate","synchronize"] {
            if !adapter.bind(py).getattr(name)?.is_callable() {return Err(PyRuntimeError::new_err("encoder close requires the configured device adapter"));}
        }
        let (capacity,task_source)=match pipeline.filter(|value|!value.is_none(py)) {
            Some(pipeline)=>{
                let pipeline=pipeline.bind(py);
                let capacity=pipeline.getattr("capacity")?.getattr("native")?.extract::<PyRef<'_,ComputeCapacity>>()?.clone();
                (Some(capacity),Some(Arc::new(pipeline.getattr("capacity")?.getattr("native")?.unbind())))
            },None=>(None,None),
        };
        Ok(Arc::new(Self {worker:PinnedWorker::new()?,context:Mutex::new(None),sealed:AtomicBool::new(false),hook_done:AtomicBool::new(false),drained:AtomicBool::new(false),hook_running:std::sync::atomic::AtomicBool::new(false),executors:original,hook:Arc::new(hook),unverified_close_result:std::sync::Mutex::new(None),adapter:Arc::new(adapter),tasks:Mutex::new(HashMap::new()),capacity,task_source}))
    }
    async fn shutdown(&self,wait:bool)->Result<Vec<String>,String> {
        let mut errors=Vec::new();
        if let Some(capacity)=&self.capacity {capacity.quiesce();}
        for executor in &self.executors {
            let result=if wait {executor.drain().await}else{executor.quiesce()};
            if let Err(error)=result {errors.push(error);}
        }
        Ok(errors)
    }
    fn quiesce(self:&Arc<Self>)->Close {
        let owner=self.clone();Arc::new(move || {let owner=owner.clone();Box::pin(async move {
            owner.sealed.store(true,Ordering::Release);
            if owner.context.lock().unwrap().is_none(){return Err("compute close context is not configured".into());}
            let errors=owner.shutdown(false).await?;
            if errors.is_empty() {Ok(())}else{Err(errors.join("; "))}
        })})
    }
    fn hook_action(self:&Arc<Self>,callback_owner:Arc<ImportedOwner>)->Close {
        let owner=self.clone();Arc::new(move || {let owner=owner.clone();let callback_owner=callback_owner.clone();Box::pin(async move {
            if owner.hook_done.load(Ordering::Acquire){return Ok(());}
            let captured=owner.clone();
            owner.worker.call(move |py| {
                if captured.unverified_close_result.lock().unwrap().is_some() {
                    return Err(PyRuntimeError::new_err("encoder numerical close returned an unverified awaitable; the original owner is retained"));
                }
                struct Stage<'a>(&'a std::sync::atomic::AtomicBool);
                impl Drop for Stage<'_> {fn drop(&mut self) {self.0.store(false,std::sync::atomic::Ordering::Release);}}
                captured.hook_running.store(true,std::sync::atomic::Ordering::Release);
                let _stage=Stage(&captured.hook_running);
                let callback=Arc::new(HookCallback {stage:Arc::downgrade(&captured)});
                let result=omni_native_runtime::bindings::callback_scope::with_imported_close_callback(py,&callback_owner,&callback,|callback| {
                    callback.stage.upgrade().is_some_and(|stage|stage.hook_running.load(std::sync::atomic::Ordering::Acquire))
                },||captured.hook.call0(py))?;
                let inspect=py.import("inspect")?;
                if inspect.call_method1("isawaitable",(result.bind(py),))?.is_truthy()? {
                    // A fresh coroutine has started no cleanup. Close only its
                    // body to avoid an unawaited-coroutine warning; arbitrary
                    // active Future owners stay retained and are never dropped
                    // as a substitute for their missing physical contract.
                    if inspect.call_method1("iscoroutine",(result.bind(py),))?.is_truthy()? {let _=result.call_method0(py,"close");}
                    let previous=captured.unverified_close_result.lock().unwrap().replace(Arc::new(result));
                    drop(previous);
                    return Err(PyRuntimeError::new_err("encoder numerical close returned an awaitable; explicit async business cleanup is required"));
                }
                captured.hook_done.store(true,Ordering::Release);
                Ok(())
            }).map_err(message)?.await.ok_or("encoder close worker stopped")?.map_err(message)
        })})
    }
    fn drain(self:&Arc<Self>)->Close {
        let owner=self.clone();Arc::new(move || {let owner=owner.clone();Box::pin(async move {
            if owner.drained.load(Ordering::Acquire){return Ok(());}
            let context=owner.context.lock().unwrap().clone().ok_or("compute close context is not configured")?;
            let event_loop=context.event_loop;
            let observer=context.observer;
            let hook=owner.hook_action(context.callback_owner);
            let mut errors=Vec::new();
            let mut tasks_confirmed=true;
            if owner.task_source.is_some() {
                let tasks=owner.tasks.lock().unwrap().values().cloned().collect::<Vec<_>>();
                let expected=event_loop.clone();
                let checked=owner.worker.call(move|py| {
                    for task in &tasks {
                        if task.call_method0(py,"get_loop")?.as_ptr()!=expected.as_ptr() {
                            return Err(PyRuntimeError::new_err("encoder active Task belongs to a different owner loop"));
                        }
                    }
                    Ok(tasks)
                });
                let tasks=match checked {
                    Ok(receipt)=>match receipt.await {
                        Some(Ok(tasks))=>tasks,
                        Some(Err(error))=>{tasks_confirmed=false;errors.push(error.to_string());vec![]},
                        None=>{tasks_confirmed=false;errors.push("encoder Task validation receipt lost".into());vec![]},
                    },
                    Err(error)=>{tasks_confirmed=false;errors.push(error.to_string());vec![]},
                };
                let mut receipts=Vec::new();
                for task in tasks {
                    let call=observer.observe(task.clone());
                    match call {Ok(call)=>receipts.push((task,call)),Err(error)=>{tasks_confirmed=false;errors.push(error)}}
                }
                // Observation cancellation never cancels the original Task.
                for (task,receipt) in receipts {
                    match receipt.await {
                        Some(Ok(()))=>{},
                        Some(Err(error))=>{
                            let cancelled=omni_native_runtime::bindings::python::with_python(|py| {
                                py.import("asyncio").and_then(|module|module.getattr("CancelledError"))
                                    .is_ok_and(|kind|error.matches(py,&kind).unwrap_or(false))
                            });
                            if !cancelled{errors.push(format!("encoder original Task: {error}"));}
                        },
                        None=>{tasks_confirmed=false;errors.push("encoder Task observation stopped".into());}
                    }
                    // An adaptation/transport error is not a physical Task
                    // receipt. Independently check the original Task before
                    // freeing numerical resources, including failure cases.
                    let terminal=owner.worker.call(move|py|task.call_method0(py,"done")?.extract::<bool>(py));
                    match terminal {
                        Ok(receipt)=>match receipt.await {
                            Some(Ok(true))=>{},
                            _=>{tasks_confirmed=false;errors.push("encoder original Task terminal state is unconfirmed".into());}
                        },
                        Err(error)=>{tasks_confirmed=false;errors.push(format!("encoder original Task terminal query: {error}"));}
                    }
                }
            }
            let physical=owner.shutdown(true).await?;
            let joined=physical.is_empty();errors.extend(physical);
            if joined && tasks_confirmed {
                // Device-wide fence on ONLY the actual configured adapter.
                // Joining host threads is not a CUDA stream completion proof.
                let adapter=owner.adapter.clone();
                let physical=owner.worker.call(move |py| {
                    adapter.call_method0(py,"activate")?;
                    adapter.call_method0(py,"synchronize")?;
                    Ok(())
                }).map_err(message)?.await.ok_or("encoder device fence worker stopped")?.map_err(message);
                match physical {
                    Err(error)=>errors.push(format!("encoder device physical fence: {error}")),
                    Ok(())=>{
                        // Preserve the actual bound business cleanup, before
                        // request/MM retirement as in the original Role API.
                        let result=hook().await;
                        if let Err(error)=result {errors.push(format!("encoder business close: {error}"));}
                    }
                }
            }
            if errors.is_empty() {
                // Retire only this phase's adaptation metadata after its real
                // physical receipt. Keeping it in the resource owner would
                // retain the original dispatcher/loop after RoleClosePlan drops.
                owner.drained.store(true,Ordering::Release);
                let context=owner.context.lock().unwrap().take();
                // Each cdylib has its own PyO3 deferred-decref pool. The CF
                // continuation reacquiring GIL cannot flush the SDK's pool.
                // Retire BOTH the stored context and this flight's local
                // capabilities under this provider's GIL before acknowledging.
                omni_native_runtime::bindings::python::with_python(|_|drop((context,event_loop,observer,hook)));
                Ok(())
            } else {Err(errors.join("; "))}
        })})
    }
}

struct ComputeParticipant(Arc<ComputeClose>);
impl Participant for ComputeParticipant {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {
        use omni_native_runtime::service_abi::ExecutionContract as Contract;
        Contract::MODEL_COMPUTE
    }
    fn configure(&self,py:Python<'_>,observer:&Bound<'_,PyAny>,event_loop:&Bound<'_,PyAny>,owner:&Bound<'_,PyAny>)->PyResult<()> {
        let context=Context {observer:Observer::import(observer)?,event_loop:Arc::new(event_loop.clone().unbind()),callback_owner:ImportedOwner::import(owner)?};
        let mut current=self.0.context.lock().unwrap();
        if current.as_ref().is_some_and(|previous|!previous.callback_owner.same_owner(&context.callback_owner)) {
            return Err(PyRuntimeError::new_err("compute close participant is already bound to another coordinator"));
        }
        if self.0.sealed.load(Ordering::Acquire){return Err(PyRuntimeError::new_err("compute close context is sealed"));}
        let previous=current.replace(context);drop(current);drop(previous);let _=py;Ok(())
    }
    fn admit(&self,py:Python<'_>,source:&Bound<'_,PyAny>,value:&Bound<'_,PyAny>)->PyResult<()> {
        let Some(expected)=&self.0.task_source else{return Err(PyRuntimeError::new_err("compute owner has no Task ledger"));};
        if expected.as_ptr()!=source.as_ptr(){return Err(PyRuntimeError::new_err("encoder Task ledger does not belong to this Role's registered compute owner"));}
        if self.0.sealed.load(Ordering::Acquire){return Err(PyRuntimeError::new_err("compute admission is sealed"));}
        let expected_loop=py.import("asyncio")?.call_method0("get_running_loop")?;
        if value.call_method0("get_loop")?.as_ptr()!=expected_loop.as_ptr() {
            return Err(PyRuntimeError::new_err("encoder active Task belongs to a different owner loop"));
        }
        self.0.tasks.lock().unwrap().insert(value.as_ptr() as usize,Arc::new(value.clone().unbind()));Ok(())
    }

    fn quiesce(&self)->Close{self.0.quiesce()}
    fn drain(&self)->Close{self.0.drain()}
}
/// Native numerical domains and their real business teardown callback.
#[pyclass(name="NativeComputeClose",module="omni_flow_data_flow_v2_native")]
pub(crate) struct NativeComputeClose {owner:Arc<ComputeClose>,exported:bool}
#[pymethods]
impl NativeComputeClose {
    #[new]
    #[pyo3(signature=(executors,hook,device_adapter,pipeline=None))]
    fn new(py:Python<'_>,executors:Vec<Py<PyAny>>,hook:Py<PyAny>,device_adapter:Py<PyAny>,pipeline:Option<Py<PyAny>>)->PyResult<Self> {
        Ok(Self{owner:ComputeClose::new(py,executors,hook,device_adapter,pipeline)?,exported:false})
    }
    #[getter]
    fn active_task_count(&self)->usize {self.owner.tasks.lock().unwrap().len()}
    fn retire_task(&self,value:&Bound<'_,PyAny>) {
        let task=self.owner.tasks.lock().unwrap().remove(&(value.as_ptr() as usize));drop(task);
    }
    fn native_participant(&mut self,py:Python<'_>)->PyResult<Py<PyAny>> {
        if self.exported{return Err(PyRuntimeError::new_err("compute close participant was already exported"));}
        let capsule=close_participant::export(py,Arc::new(ComputeParticipant(self.owner.clone())))?;
        self.exported=true;Ok(capsule)
    }
}
