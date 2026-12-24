//! MM/media callback boundary over the native resource generation coordinator.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::python_execution::future_to_python;
use crate::python_roles::PythonRequestKey;
use crate::roles::resources::{
    ReleaseGate, RequestResourceCoordinator, RequestResourceHold, ResourceRelease, ReleasePhase, ResourceReleaseFuture,
};
use crate::{Error, Result};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
#[path = "python_resource_compat.rs"]
mod compatibility;


pub(crate) fn require_async_callback(py: Python<'_>, callback: &Py<PyAny>) -> PyResult<()> {
    let asynchronous = py.import("omni_flow.utils.native_runtime.callbacks")?
        .getattr("is_async_coroutine_callable")?.call1((callback,))?.extract::<bool>()?;
    if asynchronous { Ok(()) } else {
        Err(pyo3::exceptions::PyTypeError::new_err("resource callback must be async"))
    }
}

struct AsyncCallbacks {
    callbacks:[Option<Arc<Py<PyAny>>>;3],
    dispatcher:omni_native_runtime::bindings::dispatch::DispatchSender,
}
struct PythonRelease {
    snapshot: Mutex<Option<(std::sync::Weak<crate::python_role_lifecycle::RoleLifecycle>, std::sync::Weak<dyn ResourceRelease>)>>,
    native:Mutex<Option<(std::sync::Weak<crate::python_role_lifecycle::RoleLifecycle>,bool)>>,
    asynchronous:Mutex<Option<Arc<AsyncCallbacks>>>,
    // Opaque SDK exception objects belong to the native generation. Control
    // flow still carries only Error; the compatibility Future restores the
    // original object when publishing the SDK outcome.
    errors: Arc<Mutex<HashMap<(crate::protocol::RequestKey, u64), (String, Arc<PyErr>)>>>,
}
impl PythonRelease {
    fn exception(&self, py: Python<'_>, failure: Error) -> PyErr {
        let message = failure.to_string();
        let original = self
            .errors
            .lock()
            .unwrap()
            .values()
            .find(|(recorded, _)| recorded == &message)
            .map(|(_, error)| error.clone());
        original
            .map(|error| error.clone_ref(py))
            .unwrap_or_else(|| error(failure))
    }
    fn retain_generations(&self, generations: &std::collections::HashSet<u64>) {
        let removed = {
            let mut errors = self.errors.lock().unwrap();
            let expired = errors
                .keys()
                .filter(|(_, generation)| !generations.contains(generation))
                .cloned()
                .collect::<Vec<_>>();
            expired
                .into_iter()
                .filter_map(|key| errors.remove(&key))
                .collect::<Vec<_>>()
        };
        drop(removed);
    }

}
struct NativeLifecycleRelease { owner: Arc<crate::python_role_lifecycle::RoleLifecycle> }
impl ResourceRelease for NativeLifecycleRelease {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        self.owner.execution_contract()
    }
    fn nonblocking_release(&self) -> bool {
        true
    }
    fn native_snapshot(&self) -> Result<Arc<dyn ResourceRelease>> {
        Ok(Arc::new(Self {owner: self.owner.clone()}))
    }
    fn native_scope(&self, request: &crate::protocol::RequestKey) -> Result<Box<dyn Send + Sync>> {
        self.owner.native_scope(request)
    }
    fn begin_release(&self, request: &crate::protocol::RequestKey, _generation: u64,
                     phase: ReleasePhase) -> Result<ResourceReleaseFuture> {
        let owner = self.owner.clone(); let request = request.clone();
        Ok(Box::pin(async move {
            match phase {
                ReleasePhase::Request => owner.release_request(request).await,
                ReleasePhase::Preloads | ReleasePhase::Capacity => Ok(()),
            }
        }))
    }
}
impl ResourceRelease for PythonRelease {
    fn native_snapshot(&self) -> Result<Arc<dyn ResourceRelease>> {
        loop {
            let (bound, request_default) = self.native.lock().unwrap().clone().ok_or_else(||
                Error::Runtime("native resource lifecycle is not bound".into()))?;
            if !request_default {
                return Err(Error::Runtime("native resource export cannot bypass business release callbacks".into()));
            }
            let owner = bound.upgrade().ok_or_else(|| Error::Runtime("resource lifecycle owner stopped".into()))?;
            // Lifecycle contract providers may reenter resource registration.
            // Capture them without holding either original binding mutex.
            let frozen = owner.native_snapshot();
            let native = self.native.lock().unwrap();
            if !native.as_ref().is_some_and(|(current, default)| *default && current.ptr_eq(&bound)) {
                drop(native);
                continue;
            }
            let frozen = frozen?;
            let mut cached = self.snapshot.lock().unwrap();
            if let Some((bound, release)) = cached.as_ref() {
                if bound.ptr_eq(&Arc::downgrade(&frozen)) {
                    if let Some(release) = release.upgrade() { return Ok(release); }
                }
            }
            let snapshot: Arc<dyn ResourceRelease> = Arc::new(NativeLifecycleRelease {owner: frozen.clone()});
            *cached = Some((Arc::downgrade(&frozen), Arc::downgrade(&snapshot)));
            return Ok(snapshot);
        }
    }
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        use omni_native_runtime::service_abi::ExecutionContract;
        // Lifecycle/async bindings are mutable. Until their complete reachable
        // graph is frozen, Rust ownership alone is no native execution proof.
        let python = self.asynchronous.lock().unwrap().is_some();
        if python { ExecutionContract::UNVERIFIED.union(ExecutionContract::PYTHON_RUNTIME) }
        else { ExecutionContract::UNVERIFIED }
    }
    fn begin_release(&self,request:&crate::protocol::RequestKey,generation:u64,phase:ReleasePhase)->Result<ResourceReleaseFuture> {
        let native=self.native.lock().unwrap().clone();
        if let Some((owner,request_default))=native {
            let use_native=match phase {ReleasePhase::Request=>request_default,ReleasePhase::Preloads=>true,ReleasePhase::Capacity=>true};
            if use_native {
                let owner=owner.upgrade().ok_or_else(||Error::Runtime("resource lifecycle owner stopped".into()))?;
                let request=request.clone();
                return Ok(Box::pin(async move {match phase {
                    ReleasePhase::Request=>owner.release_request(request).await,
                    // Preloads are owned by the original Data Flow request,
                    // not a per-activation CF subscriber table. Finalize joins
                    // Cleanup::Finish after this gate, before the graph ACK.
                    // Ending that owner here would break a later activation.
                    ReleasePhase::Preloads=>Ok(()),
                    ReleasePhase::Capacity=>Ok(()),
                }}));
            }
        }
        let binding=self.asynchronous.lock().unwrap().clone().ok_or_else(||Error::Runtime("resource release requires native lifecycle or async callbacks".into()))?;
        let which=match phase {ReleasePhase::Request=>0,ReleasePhase::Preloads=>1,ReleasePhase::Capacity=>2};
        if which==0 {let old=self.errors.lock().unwrap().remove(&(request.clone(),generation));drop(old);}
        let callback=binding.callbacks[which].clone().ok_or_else(||Error::Runtime("resource phase has neither native lifecycle nor an explicit async callback".into()))?;let raw=request.clone();
        let errors=self.errors.clone();let request=request.clone();
        let dispatched=binding.dispatcher.call_async(move |py| {
            require_async_callback(py, &callback)?;
            callback.call1(py,(PythonRequestKey {request:raw},generation))
        },move |py,value| {
            let result=value.and_then(|value| {
                if which==1 && value.bind(py).is_instance_of::<pyo3::types::PyBool>() && !value.bind(py).is_truthy()? {
                    return Err(PyRuntimeError::new_err("preload subscriber cleanup failed"));
                }
                Ok(())
            });
            result.map_err(|original| {
                let failure=Error::Runtime(format!("Python resource callback for {request:?} generation {generation}: {original}"));
                let old=errors.lock().unwrap().insert((request,generation),(failure.to_string(),Arc::new(original)));
                drop(old);failure
            })
        }).map_err(Error::Runtime)?;
        Ok(Box::pin(async move {dispatched.result.await.unwrap_or_else(||Err(Error::Runtime("resource callback dispatcher stopped".into())))}))
    }




}
fn error(error: Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
#[pyclass(
    name = "RequestResourceCoordinator",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonRequestResourceCoordinator {
    pub(crate) manager: RequestResourceCoordinator,
    backend: Arc<PythonRelease>,
}
impl PythonRequestResourceCoordinator {
    pub(crate) fn final_close_action(&self)->omni_native_runtime::close_service::Close {
        let manager=self.manager.clone();let backend=self.backend.clone();
        Arc::new(move || {let manager=manager.clone();let backend=backend.clone();Box::pin(async move {
            if manager.generation_count()!=0 || manager.physical_count()!=0 {return Err("resource coordinator still owns generations".into());}
            let binding=backend.asynchronous.lock().unwrap().take();drop(binding);
            let errors=std::mem::take(&mut *backend.errors.lock().unwrap());drop(errors);
            manager.set_scheduler(None);Ok(())
        })})
    }
}
#[pyclass(
    name = "RequestResourceGate",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonReleaseGate {
    pub(crate) manager: RequestResourceCoordinator,
    pub(crate) gate: Arc<ReleaseGate>,
}
#[pyclass(
    name = "RequestResourceHold",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonRequestResourceHold {
    pub(crate) hold: RequestResourceHold,
}
#[pymethods]
impl PythonRequestResourceHold {

    fn release_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let hold=self.hold.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {hold.release_async().await},|(),py|Ok(py.None()),error,||Ok(()))
    }
    #[getter]
    fn _released(&self) -> bool {
        self.hold.is_released()
    }
}
#[pymethods]
impl PythonReleaseGate {
    #[getter]
    fn request_key(&self) -> PythonRequestKey {
        PythonRequestKey {
            request: self.gate.request.clone(),
        }
    }
    #[getter]
    fn generation(&self) -> u64 {
        self.gate.generation
    }
    fn idle_release(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let flight = self.manager.idle_release(&self.gate).map_err(error)?;
        future_to_python(py, async move {
            flight.wait().await.unwrap_or_else(|| {
                Err(Error::Runtime(
                    "resource release coordinator stopped".into(),
                ))
            })?;
            Ok(Value::Null)
        })
    }
    fn terminal_release(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let flight = self.manager.terminal_release(&self.gate).map_err(error)?;
        future_to_python(py, async move {
            flight.wait().await.unwrap_or_else(|| {
                Err(Error::Runtime(
                    "terminal resource coordinator stopped".into(),
                ))
            })?;
            Ok(Value::Null)
        })
    }
    fn quarantine(&self, reason: String) {
        self.manager.quarantine(&self.gate.request, reason);
    }
}
#[pymethods]
impl PythonRequestResourceCoordinator {
    #[new]
    fn new() -> PyResult<Self> {
        let backend = Arc::new(PythonRelease {
            snapshot: Mutex::new(None),
            native:Mutex::new(None),
            asynchronous:Mutex::new(None),
            errors: Arc::new(Mutex::new(HashMap::new())),
        });
        let manager =
            RequestResourceCoordinator::new(backend.clone()).map_err(error)?;
        Ok(Self { manager, backend })
    }
    fn set_native_lifecycle(&self,lifecycle:&crate::python_role_lifecycle::PythonRoleLifecycle,
        request_default:bool) {
        let mut native = self.backend.native.lock().unwrap();
        *native=Some((Arc::downgrade(&lifecycle.inner),request_default));
        *self.backend.snapshot.lock().unwrap()=None;
    }
    #[pyo3(signature=(dispatcher,release_request,release_preloads=None,capacity_released=None))]
    fn set_async_callbacks(&self,py:Python<'_>,dispatcher:&omni_native_runtime::bindings::dispatch::NativeDispatchPort,
        release_request:Py<PyAny>,release_preloads:Option<Py<PyAny>>,capacity_released:Option<Py<PyAny>>)->PyResult<()> {
        let callbacks=[Some(release_request),release_preloads,capacity_released];
        for callback in callbacks.iter().flatten() {require_async_callback(py,callback)?;}
        let binding=Arc::new(AsyncCallbacks {dispatcher:dispatcher.sender()?,
            callbacks:callbacks.map(|callback|callback.map(Arc::new))});
        let old=self.backend.asynchronous.lock().unwrap().replace(binding);
        drop(old);Ok(())
    }
    fn start_generation(&self, request_key: &PythonRequestKey) -> PyResult<PythonReleaseGate> {
        Ok(PythonReleaseGate {
            manager: self.manager.clone(),
            gate: self.manager.start_generation(request_key.request.clone()).map_err(error)?,
        })
    }
    #[pyo3(signature=(request_key,media=None,*,native_media=None,dispatcher=None))]
    fn acquire_hold(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        media: Option<Py<PyAny>>,
        native_media:Option<&Bound<'_,pyo3::types::PyCapsule>>,
        dispatcher:Option<&omni_native_runtime::bindings::dispatch::NativeDispatchPort>,
    ) -> PyResult<PythonRequestResourceHold> {
        if let Some(capsule)=native_media {
            let service=omni_native_runtime::bindings::service_abi::import_capsule(capsule)?;
            let contract = service.execution_contract();
            return Ok(PythonRequestResourceHold {hold:self.manager.acquire_hold_with_contract(&request_key.request,
                Some(Box::new(move ||Box::pin(async move {
                    omni_flow_data_flow_v2::sdk::blob::release_service(service).await.map_err(|e|Error::Runtime(e.to_string()))
                }))), contract).map_err(error)?});
        }
        let release = if let Some(media) = media {
            require_async_callback(py, &media)?;
            let dispatcher=dispatcher.ok_or_else(||PyRuntimeError::new_err("media release requires async dispatcher"))?.sender()?;
            Some(Box::new(move || Box::pin(async move {
                let dispatched=dispatcher.call_async(move |py|media.call0(py),|_,value|value.map(|_|()).map_err(|error|Error::Runtime(format!("Python media release: {error}"))))
                    .map_err(Error::Runtime)?;
                dispatched.result.await.unwrap_or_else(||Err(Error::Runtime("media release dispatcher stopped".into())))
            }) as ResourceReleaseFuture) as Box<dyn FnOnce()->ResourceReleaseFuture+Send>)
        } else {None};
        Ok(PythonRequestResourceHold {
            hold: self
                .manager
                .acquire_hold(&request_key.request, release)
                .map_err(error)?,
        })
    }
    fn wait_session_releases(&self, py: Python<'_>, session: String) -> PyResult<Py<PyAny>> {
        let manager = self.manager.clone();
        future_to_python(py, async move {
            manager.wait_session_releases(&session).await?;
            Ok(Value::Null)
        })
    }
    fn wait_all_releases(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let manager = self.manager.clone();
        future_to_python(py, async move {
            manager.wait_all_releases().await?;
            Ok(Value::Null)
        })
    }
    fn finish_all_generations(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let manager = self.manager.clone();
        future_to_python(py, async move {
            manager.finish_all_generations().await?;
            Ok(Value::Null)
        })
    }
    fn wait_physical_release(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
    ) -> PyResult<Py<PyAny>> {
        let manager = self.manager.clone();
        let request = request_key.request.clone();
        future_to_python(py, async move {
            manager.wait_physical_release(&request).await?;
            Ok(Value::Null)
        })
    }
    fn quarantine(&self, request_key: &PythonRequestKey, reason: String) {
        self.manager.quarantine(&request_key.request, reason);
    }
    fn mark_origin_active(&self, request_key: &PythonRequestKey, active: bool) {
        self.manager
            .mark_origin_active(&request_key.request, active);
    }
    fn hold_count(&self, request_key: &PythonRequestKey) -> usize {
        self.manager.hold_count(&request_key.request)
    }
    fn release_hold(&self, py: Python<'_>, request_key: &PythonRequestKey) -> PyResult<()> {
        py.without_gil(|| self.manager.release_hold(&request_key.request))
            .map_err(error)
    }
    #[getter]
    fn physical_count(&self) -> usize {
        self.manager.physical_count()
    }
    #[getter]
    fn quarantined_count(&self) -> usize {
        self.manager.quarantined_count()
    }
    #[getter]
    fn session_flight_count(&self) -> usize {
        self.manager.session_flight_count()
    }
    #[getter]
    fn generation_count(&self) -> usize {
        self.manager.generation_count()
    }
    fn close(&self) -> PyResult<()> {
        if self.manager.generation_count() != 0 || self.manager.physical_count() != 0 {
            return Err(PyRuntimeError::new_err(
                "resource coordinator still owns generations",
            ));
        }
        let binding=self.backend.asynchronous.lock().unwrap().take();drop(binding);
        let errors = std::mem::take(&mut *self.backend.errors.lock().unwrap());
        drop(errors);
        self.manager.set_scheduler(None);
        Ok(())
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    compatibility::register(module)?;
    module.add_class::<PythonRequestResourceCoordinator>()?;
    module.add_class::<PythonReleaseGate>()?;
    module.add_class::<PythonRequestResourceHold>()?;
    Ok(())
}
