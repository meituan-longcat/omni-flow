//! Startup/snapshot adaptation only; framework close ordering is native.
use super::*;
use futures_util::FutureExt;
use omni_native_runtime::{close_service::{Close,CloseFuture},bindings::{dispatch::NativeDispatchPort,business::PinnedWorker}};
use crate::roles::shutdown::{ClosePlan,checkpoint};
fn noop()->Close {Arc::new(||Box::pin(async {Ok(())}))}
fn bridge(py:Python<'_>,binding:Option<&Bound<'_,PyAny>>)->PyResult<Close> {
    let Some(binding)=binding.filter(|binding|!binding.is_none()) else {return Ok(noop());};
    NativeDispatchPort::close_action(py,binding.getattr("port")?.extract()?,binding.getattr("loop")?.unbind())
}
fn service(binding:Option<&Bound<'_,pyo3::types::PyCapsule>>)->PyResult<Close> {
    binding.map(|binding|omni_native_runtime::bindings::service_abi::import_capsule(binding)
        .and_then(|service|omni_native_runtime::close_service::bind(service).map_err(PyRuntimeError::new_err)))
        .unwrap_or_else(||Ok(noop()))
}
#[derive(Clone)]
#[pyclass(name="RoleClosePlan",module="omni_flow.control_flow._native")]
pub(super) struct PythonRoleClosePlan {
    pub(super) plan:Arc<ClosePlan>,
    pub(super) shutdown:Arc<Mutex<State>>,
    pub(super) admission:crate::roles::service::RoleAdmission,
    pub(super) close_guards:Vec<omni_native_runtime::bindings::dispatch::DispatchSender>,
    business_failure:Arc<Mutex<Option<Arc<PyErr>>>>,
}
#[pymethods]
impl PythonRoleClosePlan {
    #[new]
    #[pyo3(signature=(shutdown,admission,resources,backend,dispatcher,finish,registry=None,media=None,media_service=None,cancel=None,cancel_dispatcher=None,memory_service=None,dependency_dispatcher=None,timeline=None,session_locks=None,session_service=None))]
    fn new(py:Python<'_>,shutdown:&PythonRoleShutdown,admission:&crate::python_roles::PythonRoleAdmission,
        resources:&crate::python_resources::PythonRequestResourceCoordinator,
        backend:Py<PyAny>,dispatcher:&Bound<'_,PyAny>,finish:Py<PyAny>,
        registry:Option<&crate::python_discovery::NativeServiceRegistry>,
        media:Option<&crate::python_roles::PythonRoleMediaScopes>,
        media_service:Option<&Bound<'_,pyo3::types::PyCapsule>>,
        cancel:Option<&crate::python_cancel::PythonCancelCoordinator>,cancel_dispatcher:Option<&Bound<'_,PyAny>>,
        memory_service:Option<&Bound<'_,pyo3::types::PyCapsule>>,dependency_dispatcher:Option<&Bound<'_,PyAny>>,timeline:Option<&crate::python_observability::NativeTimelineRecorder>,session_locks:Option<&crate::python_session_lock::PythonSessionLockManager>,session_service:Option<&Bound<'_,pyo3::types::PyCapsule>>)->PyResult<Self> {
        crate::python_resources::require_async_callback(py,&backend)?;
        let sender=dispatcher.getattr("port")?.extract::<PyRef<NativeDispatchPort>>()?.sender()?;
        let mut close_guards=vec![sender.clone()];
        for binding in [cancel_dispatcher,dependency_dispatcher].into_iter().flatten().filter(|binding|!binding.is_none()) {
            close_guards.push(binding.getattr("port")?.extract::<PyRef<NativeDispatchPort>>()?.sender()?);
        }
        let close_dispatcher=bridge(py,Some(dispatcher))?;
        let backend=Arc::new(backend);
        let business_sender=sender.clone();
        let business_failure=Arc::new(Mutex::new(None));let failure=business_failure.clone();
        let business:Close=Arc::new(move || {let backend=backend.clone();let sender=business_sender.clone();let failure=failure.clone();Box::pin(async move {
            let previous=failure.lock().unwrap().take();drop(previous);
            let call=sender.call_async(move |py| {
                crate::python_resources::require_async_callback(py,&backend)?;
                backend.call0(py)
            },move|_,result|result.map(|_|()).map_err(|e| {
                let message=e.to_string();*failure.lock().unwrap()=Some(Arc::new(e));message
            }))?;
            call.result.await.ok_or("business shutdown callback stopped")?
        })});
        let event_loop=dispatcher.getattr("loop")?;
        let participants={let mut state=shutdown.state.lock().unwrap();state.close_participants_sealed=true;state.close_participants.clone()};
        let observer=omni_native_runtime::bindings::dispatch_abi::export(py,sender.clone())?;
        let callback_owner=omni_native_runtime::bindings::callback_scope::export_owner(py,&shutdown.state)?;
        for participant in &participants {
            participant.configure(py,observer.bind(py),&event_loop,callback_owner.bind(py))?;
        }
        let quiesce=participants.iter().map(|binding|checkpoint(binding.quiesce())).collect::<Vec<_>>();
        let drains=participants.iter().map(|binding|checkpoint(binding.drain())).collect::<Vec<_>>();
        let registry=registry.map(|value|value.registry());
        let withdraw:Close=Arc::new(move || {let registry=registry.clone();let quiesce=quiesce.clone();Box::pin(async move {
            let mut errors=Vec::new();
            if let Err(error)=join_all(quiesce).await {errors.push(error);}
            if let Some(registry)=registry {
                match omni_native_runtime::task::submit_cpu(move ||registry.stop().map_err(|e|e.to_string())) {
                    Ok(flight)=>match flight.await {Some(Ok(()))=>{},Some(Err(error))=>errors.push(error),None=>errors.push("discovery shutdown worker stopped".into())},
                    Err(error)=>errors.push(error.into()),
                }
            }
            if errors.is_empty(){Ok(())}else{Err(errors.join("; "))}
        })});
        let state=shutdown.state.clone();
        let engine_actions:Close=Arc::new(move || {let state=state.clone();let drains=drains.clone();Box::pin(async move {
            let actions={let mut state=state.lock().unwrap();state.engines_sealed=true;state.engines.clone()};
            let mut errors=Vec::new();
            if let Err(error)=join_all(actions).await {errors.push(error);}
            let batches={let mut state=state.lock().unwrap();state.batches_sealed=true;state.batches.clone()};
            if let Err(error)=join_all(batches).await {errors.push(error);}
            // Original async receipts + participant physical cleanup must
            // complete before resources.finish_all_generations or MM close.
            // A failed predecessor receipt can still own callbacks which
            // access numerical resources. Retain participant/MM owners for retry; a
            // current empty Task set cannot replace that missing proof.
            if errors.is_empty() {
                if let Err(error)=join_all(drains).await {errors.push(error);}
            }
            if errors.is_empty(){Ok(())}else{Err(errors.join("; "))}
        })});
        let mut actions=Vec::<Close>::new();
        let manager=resources.manager.clone();
        actions.push(Arc::new(move || {let manager=manager.clone();Box::pin(async move {
            manager.wait_all_releases().await.map_err(|e|e.to_string())?;
            manager.finish_all_generations().await.map_err(|e|e.to_string())
        })}));
        let state=shutdown.state.clone();
        actions.push(Arc::new(move || {let state=state.clone();Box::pin(async move {
            let actions={let mut state=state.lock().unwrap();state.batches_sealed=true;state.batches.clone()};
            join_all(actions).await
        })}));
        if let Some(media)=media {let media=media.inner.clone();actions.push(Arc::new(move || {let media=media.clone();Box::pin(async move {media.close().await.map_err(|e|e.to_string())})}));}
        actions.push(service(media_service)?);
        if let Some(cancel)=cancel {
            let close=cancel.close_action();let dispatcher=bridge(py,cancel_dispatcher)?;
            actions.push(Arc::new(move || {let close=close.clone();let dispatcher=dispatcher.clone();Box::pin(async move {
                // Accepted business cancellation may still call its actual
                // registered hook through this port while stop drains it.
                // Port teardown cannot precede that original physical owner.
                close().await?;
                dispatcher().await
            })}));
        } else {actions.push(bridge(py,cancel_dispatcher)?);}
        // Graph terminal preserves resident sessions between activations.
        // Accepted cancellation hooks must finish using those same owners
        // before final retirement. Their session finalizers still need the
        // original numerical workers and MM, which close only afterwards.
        actions.push(service(session_service)?);
        let worker=PinnedWorker::new()?;let finish=Arc::new(finish);
        let final_host:Close=Arc::new(move || {let worker=worker.clone();let finish=finish.clone();Box::pin(async move {
            worker.call(move |py|finish.call0(py).map(|_|())).map_err(|e|e.to_string())?
                .await.ok_or("host shutdown worker stopped")?.map_err(|e|e.to_string())
        })});
        let mut infrastructure=vec![service(memory_service)?,bridge(py,dependency_dispatcher)?,resources.final_close_action()];
        if let Some(timeline)=timeline {let recorder=timeline.recorder.clone();infrastructure.push(Arc::new(move || {let recorder=recorder.clone();Box::pin(async move {
            omni_native_runtime::task::submit_cpu(move || {recorder.stop();recorder.aggregator().set_submit_hook(None);})
                .map_err(str::to_owned)?.await.ok_or_else(||"timeline close worker stopped".into())
        })}));}
        if let Some(locks)=session_locks {infrastructure.push(locks.close_action());}
        let role_admission=admission.admission.clone();
        infrastructure.push(Arc::new(move || {let admission=role_admission.clone();Box::pin(async move {admission.mark_stopped().map_err(|e|e.to_string())})}));
        infrastructure.push(close_dispatcher);infrastructure.push(final_host);
        Ok(Self {shutdown:shutdown.state.clone(),admission:admission.admission.clone(),close_guards,business_failure,plan:Arc::new(ClosePlan {withdraw:checkpoint(withdraw),engines:checkpoint(engine_actions),resources:actions.into_iter().map(checkpoint).collect(),backend:checkpoint(business),
            infrastructure:infrastructure.into_iter().map(checkpoint).collect()})})
    }
}
impl PythonRoleShutdown {
    pub(super) fn start_close(&self,plan:&PythonRoleClosePlan,dependency_lost:bool)->PyResult<super::NativeClose> {
        if !Arc::ptr_eq(&self.state,&plan.shutdown) {return Err(PyRuntimeError::new_err("shutdown plan belongs to another Role"));}
        let mut state=self.state.lock().unwrap();
        if let Some(flight)=&state.native_flight {
            if !flight.peek().is_some_and(|result|result.is_err()) {return Ok(flight.clone());}
        }
        if state.flight.is_some() {return Err(PyRuntimeError::new_err("cannot mix legacy shutdown claims with native close"));}
        let (generation,owner)=state.gate.claim();
        if !owner {return Err(PyRuntimeError::new_err("shutdown owner has no native close flight"));}
        let drained=state.gate.drained();let shared=self.state.clone();let admission=plan.admission.clone();
        let business_failure=plan.business_failure.clone();let plan=plan.plan.clone();
        admission.close_admission();
        let flight=omni_native_runtime::task::submit_owned(async move {
            let result=async {
                drained.await.ok_or("role admission barrier stopped")?;
                plan.drain(dependency_lost).await?;
                if dependency_lost {Err("Role MM dependency lost".into())} else {Ok(())}
            }.await;
            let complete=shared.lock().unwrap().gate.complete(generation,result.is_ok()).map_err(|e|e.to_string());
            result.and(complete).map_err(|message|Arc::new(super::CloseFailure {
                message,business:business_failure.lock().unwrap().clone(),
            }))
        });
        let flight=match flight {
            Ok(flight)=>flight,
            Err(error)=>{
                state.gate.complete(generation,false).map_err(|e|PyRuntimeError::new_err(e.to_string()))?;
                return Err(PyRuntimeError::new_err(error));
            }
        };
        let flight=async move {flight.await.ok_or_else(||Arc::new(super::CloseFailure {
            message:"native role shutdown owner stopped".into(),business:None,
        }))?}.boxed().shared();
        let previous=state.native_flight.replace(flight.clone());
        drop(state);drop(previous);Ok(flight)
    }
}

async fn join_all(actions:Vec<Close>)->std::result::Result<(),String> {
    let results=futures_util::future::join_all(actions.iter().map(crate::roles::shutdown::run_close)).await;
    let errors=results.into_iter().filter_map(Result::err).collect::<Vec<_>>();
    if errors.is_empty(){Ok(())}else{Err(errors.join("; "))}
}
pub(super) fn engine_action(py:Python<'_>,binding:&Bound<'_,PyAny>)->PyResult<(Close,omni_native_runtime::bindings::dispatch::DispatchSender)> {
    let engine=binding.getattr("_native")?.extract::<PyRef<crate::python_execution::PythonControlFlowEngine>>()?.engine.clone();
    let dispatcher=binding.getattr("_dispatcher_binding")?;let tail=bridge(py,Some(&dispatcher))?;
    let guard=dispatcher.getattr("port")?.extract::<PyRef<NativeDispatchPort>>()?.sender()?;
    Ok((Arc::new(move || {let engine=engine.clone();let tail=tail.clone();Box::pin(async move {
        engine.close_with(tail).await.map_err(|e|e.to_string())
    }) as CloseFuture}),guard))
}
pub(super) fn batch_action(binding:&Bound<'_,PyAny>)->PyResult<(Close,Option<crate::python_batching::BatchCloseGuard>)> {
    if let Ok(batch)=binding.extract::<PyRef<crate::python_batching::PythonDynamicBatchingManager>>() {return Ok((batch.close_action(),Some(batch.close_guard())));}
    let fence=binding.extract::<PyRef<crate::python_batching::PythonBatchingFence>>()?.fence.clone();
    Ok((Arc::new(move || {let fence=fence.clone();Box::pin(async move {fence.close();Ok(())})}),None))
}
