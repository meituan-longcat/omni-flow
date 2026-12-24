//! Native default finalization shared by every Role and graph plan.
//! MM admission and teardown use the original native Data Flow service.
use crate::{Error, Result, protocol::RequestKey};
use crate::python_execution::{callback_error, request_initialization::RequestInitialization};
use crate::python_graph_call::RegistryBinding;
use crate::python_payload::PayloadInner;
use crate::python_roles::{MediaScopes, PythonRequestKey};

use omni_native_runtime::bindings::{dispatch::{DispatchSender, NativeDispatchPort}, future::{NativeCompletionPort, bound_owned_future_to_python}, python::PythonBoundary as _};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

pub(crate) struct RoleLifecycle {
    initialization: RequestInitialization,
    native_only: bool,
    compute_release: Option<crate::extensions::compute_release::ComputeRelease>,
    inbound_override:Option<Arc<Py<PyAny>>>,
    active: crate::roles::hooks::ActiveCancelInterfaces,
    registry: Option<RegistryBinding>,
    dispatcher: DispatchSender,
    bindings: Mutex<LifecycleBindings>,
}
struct LifecycleBindings {
    revision: u64,
    arenas: Vec<Arc<PayloadInner>>,
    media: Option<Arc<MediaScopes>>,
    snapshot: Option<std::sync::Weak<RoleLifecycle>>,
}
impl RoleLifecycle {
    pub(crate) fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        use omni_native_runtime::service_abi::ExecutionContract;
        // The initialization resource coordinator refers back to this owner.
        // Only the cleanup service is called here; do not recurse through it.
        let mut effects = self.initialization.cleanup_execution_contract();
        if let Some(compute) = &self.compute_release {
            effects = effects.union(compute.execution_contract());
        }
        if self.inbound_override.is_some() {
            effects = effects.union(ExecutionContract::PYTHON_RUNTIME);
        }
        if self.native_only {
            let media = self.bindings.lock().unwrap().media.clone();
            if let Some(media) = media { effects = effects.union(media.execution_contract()); }
            return effects;
        }
        // Arenas may acquire owned Python objects (and destructors) after
        // startup. Mutable media/arena bindings have not yet been sealed.
        effects = effects.union(ExecutionContract::UNVERIFIED);
        if !self.bindings.lock().unwrap().arenas.is_empty() {
            effects = effects.union(ExecutionContract::PYTHON_RUNTIME);
        }
        let media = self.bindings.lock().unwrap().media.clone();
        if let Some(media) = media { effects = effects.union(media.execution_contract()); }
        effects
    }
    pub(crate) fn native_snapshot(&self) -> Result<Arc<Self>> {
        if self.inbound_override.is_some() {
            return Err(Error::Runtime("native lifecycle cannot bypass custom inbound cleanup".into()));
        }
        loop {
            let (revision, arenas, media) = {
                let bindings = self.bindings.lock().unwrap();
                if let Some(snapshot) = bindings.snapshot.as_ref().and_then(std::sync::Weak::upgrade) {
                    return Ok(snapshot);
                }
                (bindings.revision, bindings.arenas.clone(), bindings.media.clone())
            };
            let snapshot = Arc::new(Self {
                initialization: self.initialization.clone(), native_only: true,
                compute_release: self.compute_release.clone(), inbound_override: None,
                active: self.active.clone(), registry: self.registry.clone(), dispatcher: self.dispatcher.clone(),
                bindings: Mutex::new(LifecycleBindings {
                    revision: 0, arenas, media, snapshot: None}),
            });
            // A provider may reenter binding registration. Validate outside the
            // original mutex, then publish only if that capture is still current.
            let contract = snapshot.execution_contract().require_native_framework("Role resource lifecycle", false)
                .map_err(Error::Runtime);
            let mut bindings = self.bindings.lock().unwrap();
            if bindings.revision != revision { drop(bindings); continue; }
            if let Some(existing) = bindings.snapshot.as_ref().and_then(std::sync::Weak::upgrade) {
                return Ok(existing);
            }
            contract?;
            bindings.snapshot = Some(Arc::downgrade(&snapshot));
            return Ok(snapshot);
        }
    }
    pub(crate) fn native_scope(&self, request: &RequestKey) -> Result<Box<dyn Send + Sync>> {
        if !self.native_only {
            return Err(Error::Runtime("native lifecycle scope requires an exported binding".into()));
        }
        let mut guards = Vec::new();
        let arenas = self.bindings.lock().unwrap().arenas.clone();
        for arena in &arenas {
            guards.push(arena.native_scope(request)?);
        }
        Ok(Box::new(guards))
    }
    async fn memory_call(&self, request: &RequestKey, name: &'static str, cancel: Option<bool>) -> Result<()> {
        if let Some(cleanup)=&self.initialization.cleanup {
            return cleanup.call(request,name,cancel.unwrap_or(false),self.dispatcher.clone()).await;
        }
        Err(Error::Runtime("native request cleanup service is not bound".into()))
    }
    pub(crate) async fn release_request(&self, request: RequestKey) -> Result<()> {
        let compute_ticket=match &self.compute_release {Some(owner)=>Some(owner.begin(&request).await?),None=>None};
        if let Some(callback)=&self.inbound_override {
            let callback=callback.clone();let key=request.clone();
            let call=self.dispatcher.call_async(move |py| {
                crate::python_execution::require_async_hook(py, &callback, "inbound resource release")?;
                callback.call1(py,(PythonRequestKey {request:key},))
            },|_,result|result.map(|_|()).map_err(callback_error)).map_err(Error::Runtime)?;
            call.result.await.ok_or_else(||Error::Runtime("inbound release callback stopped".into()))??;
        } else {
            self.release_inbound_media(request.clone()).await?;
        }
        // Resource quiescence includes all downstream consumers. Origin media
        // is temporary too; retire this generation before reopening admission.
        // MediaScopes removes only the drained scope, so the next activation
        // can stage fresh media under the same graph request.
        self.before_terminal(request.clone()).await?;
        let cancelled=self.active.reason(&request).is_some();
        self.memory_call(&request,"prepare_request_release",Some(cancelled)).await?;
        self.memory_call(&request,"release_tmp_cache",None).await?;
        if cancelled {
            self.initialization.finish_request(&request,true).await?;
        }
        if let Some(ticket)=compute_ticket {ticket.complete().await?;}
        Ok(())
    }
    pub(crate) async fn release_inbound_media(&self, request: RequestKey) -> Result<()> {
        let arenas=self.bindings.lock().unwrap().arenas.clone();
        for arena in arenas {
            if self.native_only { arena.release_native_media(&request)?; }
            else { arena.release_media_async(&request,Some(self.dispatcher.clone())).await.map_err(callback_error)?; }
        }
        Ok(())
    }
    pub(crate) async fn before_terminal(&self, request: RequestKey) -> Result<()> {
        let media = self.bindings.lock().unwrap().media.clone();
        if let Some(media) = media {
            media.release(request).await?;
        }
        Ok(())
    }
    pub(crate) async fn finalize(&self, request: RequestKey, origin: bool) -> Result<()> {
        self.initialization.finish_request(&request, self.active.reason(&request).is_some()).await?;
        // Each arena is registered once when its SDK boundary is constructed.
        // Retire outside the collection lock: dropping objects can reenter.
        let arenas = self.bindings.lock().unwrap().arenas.clone();
        for arena in arenas { arena.retire(&request); }
        if origin {
            if let Some(registry) = &self.registry { registry.registration(request, true).await?; }
        }
        Ok(())
    }
}
#[pyclass(name="RoleLifecycle", module="omni_flow.control_flow._native")]
pub(crate) struct PythonRoleLifecycle {pub(crate) inner: Arc<RoleLifecycle>}
#[pymethods]
impl PythonRoleLifecycle {
    #[new]
    #[pyo3(signature=(memory,resources,active,dispatcher,registry=None,media=None,inbound_override=None,compute_service=None))]
    fn new(py: Python<'_>, memory: &Bound<'_, PyAny>,
        resources: &crate::python_resources::PythonRequestResourceCoordinator,
        active: &crate::python_hooks::PythonActiveCancelInterfaces,
        dispatcher: &NativeDispatchPort, registry: Option<Py<PyAny>>,
        media: Option<&crate::python_roles::PythonRoleMediaScopes>, inbound_override:Option<Py<PyAny>>,compute_service:Option<&Bound<'_,pyo3::types::PyCapsule>>) -> PyResult<Self> {
        if let Some(callback) = &inbound_override {
            crate::python_execution::require_async_hook(py, callback, "inbound resource release")?;
        }
        let compute_service=compute_service.map(omni_native_runtime::bindings::service_abi::import_capsule).transpose()?;
        let compute_release=compute_service.map(|service|py.without_gil(||crate::extensions::compute_release::ComputeRelease::bind(service)))
            .transpose().map_err(crate::python_graph_call::error)?;
        let dispatcher = dispatcher.sender()?;
        let initialization = RequestInitialization::new(resources.manager.clone(), None, None,
            Some(memory), None, None, Arc::new(Mutex::new(Some(dispatcher.clone()))))?;
        let registry = registry.map(|value| RegistryBinding::new(py, value)).transpose()?;
        Ok(Self {inner: Arc::new(RoleLifecycle {initialization,native_only:false,compute_release,
            inbound_override:inbound_override.map(Arc::new),active: active.active.clone(),
            registry, dispatcher, bindings: Mutex::new(LifecycleBindings {
                revision: 0, arenas: vec![], media: media.map(|value| value.inner.clone()), snapshot: None})})})
    }
    fn add_arena(&self, arena: &crate::python_payload::PythonPayloadBoundary) -> PyResult<()> {
        let reservation = {
            let mut bindings = self.inner.bindings.lock().unwrap();
            if bindings.arenas.iter().any(|value| Arc::ptr_eq(value, &arena.inner)) { return Ok(()); }
            if bindings.snapshot.as_ref().is_some_and(|snapshot| snapshot.strong_count() > 0) {
                return Err(pyo3::exceptions::PyRuntimeError::new_err("native lifecycle export freezes its arena bindings"));
            }
            let mut reservation = arena.inner.reserve_native_media_rebind(bindings.media.clone())
                .map_err(crate::python_graph_call::error)?;
            reservation.commit();
            bindings.arenas.push(arena.inner.clone());
            bindings.revision = bindings.revision.wrapping_add(1);
            bindings.snapshot = None;
            reservation
        };
        drop(reservation);
        Ok(())
    }
    #[pyo3(signature=(media=None))]
    fn set_media(&self, media: Option<&crate::python_roles::PythonRoleMediaScopes>) -> PyResult<()> {
        let media = media.map(|value| value.inner.clone());
        let (previous, reservations) = {
            let mut bindings = self.inner.bindings.lock().unwrap();
            let unchanged = match (&bindings.media, &media) {
                (None, None) => true,
                (Some(current), Some(next)) => Arc::ptr_eq(current, next),
                _ => false,
            };
            if unchanged { return Ok(()); }
            if bindings.snapshot.as_ref().is_some_and(|snapshot| snapshot.strong_count() > 0) {
                return Err(pyo3::exceptions::PyRuntimeError::new_err("native lifecycle export freezes its media binding"));
            }
            // Reserve every original arena before publishing any replacement.
            // No snapshot can capture a partially rebound media owner.
            let mut reservations = bindings.arenas.iter().map(|arena|
                arena.reserve_native_media_rebind(media.clone())).collect::<Result<Vec<_>>>()
                .map_err(crate::python_graph_call::error)?;
            for reservation in &mut reservations { reservation.commit(); }
            bindings.revision = bindings.revision.wrapping_add(1);
            bindings.snapshot = None;
            (std::mem::replace(&mut bindings.media, media), reservations)
        };
        drop(reservations);
        drop(previous);
        Ok(())
    }
    fn release_inbound_media_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,request:&PythonRequestKey)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();let request=request.request.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {owner.release_inbound_media(request).await},
            |(),py|Ok(py.None()),crate::python_graph_call::error,||Ok(()))
    }
    fn release_request_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,request:&PythonRequestKey)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();let request=request.request.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {owner.release_request(request).await},
            |(),py|Ok(py.None()),crate::python_graph_call::error,||Ok(()))
    }
    fn before_terminal_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &NativeCompletionPort, request: &PythonRequestKey) -> PyResult<Py<PyAny>> {
        let owner = self.inner.clone(); let request = request.request.clone();
        bound_owned_future_to_python(py, event_loop, port, async move {owner.before_terminal(request).await},
            |(), py| Ok(py.None()), crate::python_graph_call::error, || Ok(()))
    }
    fn finalize_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &NativeCompletionPort, request: &PythonRequestKey, origin: bool) -> PyResult<Py<PyAny>> {
        let owner = self.inner.clone(); let request = request.request.clone();
        bound_owned_future_to_python(py, event_loop, port, async move {owner.finalize(request, origin).await},
            |(), py| Ok(py.None()), crate::python_graph_call::error, || Ok(()))
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonRoleLifecycle>()
}
