//! Python Future/exception boundary; lifecycle decisions belong to ShutdownGate.
use crate::roles::shutdown::ShutdownGate;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::sync::{Arc, Mutex};

#[path="python_role_close.rs"]
mod role_close;
struct CloseFailure {message:String,business:Option<Arc<PyErr>>}
impl std::fmt::Display for CloseFailure {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {self.message.fmt(f)}
}
impl CloseFailure {
    fn project(&self,py:Python<'_>)->PyErr {
        let error=PyRuntimeError::new_err(self.message.clone());
        if let Some(original)=&self.business {error.set_cause(py,Some(original.clone_ref(py)));}
        error
    }
}
type NativeClose=futures_util::future::Shared<futures_util::future::BoxFuture<'static,std::result::Result<(),Arc<CloseFailure>>>>;
struct State {
    native_flight:Option<NativeClose>,
    engines:Vec<omni_native_runtime::close_service::Close>,
    engine_guards:Vec<omni_native_runtime::bindings::dispatch::DispatchSender>,
    batches:Vec<omni_native_runtime::close_service::Close>,
    batch_guards:Vec<crate::python_batching::BatchCloseGuard>,
    close_participants:Vec<Arc<omni_native_runtime::bindings::close_participant::ImportedParticipant>>,
    close_participants_sealed:bool,
    engines_sealed:bool,
    batches_sealed:bool,
    gate: ShutdownGate,
    flight: Option<(u64, Py<PyAny>)>,
}
#[pyclass(name = "RoleShutdown", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonRoleShutdown {
    state: Arc<Mutex<State>>,
}
// The remote initializer retains the same shutdown admission as Python
// graph startup. Completion resolves outside the state lock, without Python.
#[derive(Clone)]
pub(crate) struct AdmissionOwner(Arc<Mutex<State>>);
pub(crate) struct AdmissionGuard(AdmissionOwner);
impl AdmissionOwner {
    pub(crate) fn enter(&self) -> crate::Result<AdmissionGuard> {
        self.0.lock().unwrap().gate.begin()?;
        Ok(AdmissionGuard(self.clone()))
    }
}
impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        let waiters = self.0.0.lock().unwrap().gate.end().expect("owned admission");
        for waiter in waiters { waiter.resolve(()); }
    }
}
impl PythonRoleShutdown {
    fn ensure_external_close(&self,py:Python<'_>,plan:&role_close::PythonRoleClosePlan)->PyResult<()> {
        if !Arc::ptr_eq(&self.state,&plan.shutdown) {return Err(PyRuntimeError::new_err("shutdown plan belongs to another Role"));}
        // Clone capabilities under the original owner lock; querying the actual
        // current callback may acquire the GIL/context and must run outside it.
        let (guards,batches)={let state=self.state.lock().unwrap();(state.engine_guards.clone(),state.batch_guards.clone())};
        for guard in guards.iter().chain(&plan.close_guards) {guard.ensure_external_close(py)?;guard.ensure_confirmed_close(py)?;}
        for guard in batches {guard.ensure_external_close(py)?;}
        Ok(())
    }
    fn ensure_not_numerical_reentry(&self,py:Python<'_>)->PyResult<()> {
        omni_native_runtime::bindings::callback_scope::ensure_external(py,&self.state)
    }
    pub(crate) fn admission_owner(&self) -> AdmissionOwner {
        AdmissionOwner(self.state.clone())
    }
}
fn error(error: crate::Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
#[pymethods]
impl PythonRoleShutdown {
    #[new]
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                gate: ShutdownGate::default(),
                flight: None,
                native_flight:None,engines:vec![],engine_guards:vec![],batches:vec![],batch_guards:vec![],engines_sealed:false,batches_sealed:false,close_participants:vec![],close_participants_sealed:false,
            })),
        }
    }
    fn register_close_participant(&self,participant:&Bound<'_,PyAny>)->PyResult<usize> {
        let binding=omni_native_runtime::bindings::close_participant::ImportedParticipant::import(participant)?;
        let mut state=self.state.lock().unwrap();
        if state.close_participants_sealed{return Err(PyRuntimeError::new_err("Role close participant ownership is sealed"));}
        if state.close_participants.iter().any(|existing|existing.same_provider(&binding)){return Err(PyRuntimeError::new_err("Role close participant is already registered"));}
        if !binding.claim(){return Err(PyRuntimeError::new_err("close participant is already registered with a coordinator"));}
        let registration=state.close_participants.len();state.close_participants.push(binding);Ok(registration)
    }
    fn admit_close_participant(&self,py:Python<'_>,registration:usize,source:&Bound<'_,PyAny>,value:&Bound<'_,PyAny>)->PyResult<()> {
        // Keep the ORIGINAL admission guard through the participant-local ledger
        // update. No CF mutex may be held while that operation can reenter Python.
        let binding=self.state.lock().unwrap().close_participants.get(registration).cloned()
            .ok_or_else(||PyRuntimeError::new_err("unknown Role close participant registration"))?;
        let _admission=self.admission_owner().enter().map_err(error)?;
        binding.admit(py,source,value)
    }
    fn register_engine(&self,py:Python<'_>,engine:&Bound<'_,PyAny>)->PyResult<()> {
        let (action,guard)=role_close::engine_action(py,engine)?;
        // Startup may finish after close has claimed the original admission
        // barrier. Keep accepting that owner, but never let a live callback
        // add its own sender to the fence it is about to await.
        guard.ensure_external_close(py)?;
        let mut state=self.state.lock().unwrap();
        if state.engines_sealed {return Err(PyRuntimeError::new_err("Role engine ownership is sealed for shutdown"));}
        state.engines.push(action);state.engine_guards.push(guard);Ok(())
    }
    fn register_batch(&self,py:Python<'_>,batch:&Bound<'_,PyAny>)->PyResult<()> {
        let (action,guard)=role_close::batch_action(batch)?;
        if let Some(guard)=&guard {guard.ensure_external_close(py)?;}
        let mut state=self.state.lock().unwrap();
        if state.batches_sealed {return Err(PyRuntimeError::new_err("Role batch ownership is sealed for shutdown"));}
        state.batches.push(action);if let Some(guard)=guard {state.batch_guards.push(guard);}Ok(())
    }
    fn run(&self,py:Python<'_>,plan:&role_close::PythonRoleClosePlan)->PyResult<Py<PyAny>> {
        self.ensure_external_close(py,plan)?;
        self.ensure_not_numerical_reentry(py)?;
        let flight=self.start_close(plan,false)?;
        omni_native_runtime::bindings::future::future_to_python(py,flight,
            |(),py|Ok(py.None()),move|failure|omni_native_runtime::bindings::python::with_python(|py|failure.project(py)))
    }
    fn run_owned_async(&self,py:Python<'_>,plan:&role_close::PythonRoleClosePlan,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.ensure_not_numerical_reentry(py)?;
        self.ensure_external_close(py,plan)?;
        let owner=Self {state:self.state.clone()};let plan=plan.clone();
        // Subscribe before starting the original close flight. Cancellation
        // defers observation; it never cancels the accepted physical pipeline.
        omni_native_runtime::bindings::future::bound_cancellable_owned_future_to_python_with_priority(
            py,event_loop,port,async move {
                let flight=owner.start_close(&plan,false)?;
                flight.await.map_err(|failure|omni_native_runtime::bindings::python::with_python(|py|failure.project(py)))
            },|(),py|Ok(py.None()),|error|error,||Ok(()),Arc::new(||{}),
            omni_native_runtime::bindings::future::OwnerCancelPriority::FailureFirst)
    }
    fn begin(&self) -> PyResult<()> {
        self.state.lock().unwrap().gate.begin().map_err(error)
    }
    fn end(&self) -> PyResult<()> {
        let waiters = self.state.lock().unwrap().gate.end().map_err(error)?;
        for waiter in waiters {
            waiter.resolve(());
        }
        Ok(())
    }
    fn claim(&self, py: Python<'_>) -> PyResult<(u64, bool, Py<PyAny>)> {
        let candidate = omni_native_runtime::bindings::future::new_future(py)?;
        let mut state = self.state.lock().unwrap();
        let (generation, owner) = state.gate.claim();
        let previous = if owner {
            state.flight.replace((generation, candidate))
        } else {
            None
        };
        let claimed = (
            generation,
            owner,
            state.flight.as_ref().unwrap().1.clone_ref(py),
        );
        drop(state);
        drop(previous);
        Ok(claimed)
    }
    #[pyo3(signature=(generation,exception=None))]
    fn complete(
        &self,
        py: Python<'_>,
        generation: u64,
        exception: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let flight = {
            let mut state = self.state.lock().unwrap();
            state
                .gate
                .complete(generation, exception.is_none())
                .map_err(error)?;
            state.flight.as_ref().unwrap().1.clone_ref(py)
        };
        if let Some(exception) = exception {
            flight.call_method1(py, "set_exception", (exception,))?;
        } else {
            flight.call_method1(py, "set_result", (py.None(),))?;
        }
        Ok(())
    }
    fn drained(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let drained = self.state.lock().unwrap().gate.drained();
        crate::python_execution::future_to_python(py, async move {
            drained
                .await
                .ok_or_else(|| crate::Error::Runtime("Role admission barrier dropped".into()))?;
            Ok(serde_json::Value::Null)
        })
    }
    #[getter]
    fn status(&self) -> String {
        self.state.lock().unwrap().gate.status().into()
    }
    #[getter]
    fn admissions(&self) -> usize {
        self.state.lock().unwrap().gate.admissions()
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonRoleShutdown>()?;
    module.add_class::<role_close::PythonRoleClosePlan>()?;
    module.add_function(wrap_pyfunction!(watch_role_dependency, module)?)
}


/// A service Role explicitly binds its dependency observer at startup. Ordinary
/// MM clients never enable process termination. Observation retains the original
/// native MM owner; the callback port is used only for business cleanup.
#[pyfunction]
fn watch_role_dependency(
    py:Python<'_>, dispatcher:&omni_native_runtime::bindings::dispatch::NativeDispatchPort,
    memory:&Bound<'_,pyo3::types::PyCapsule>, lost:Py<PyAny>, shutdown_timeout_s:f64,
)->PyResult<Py<PyAny>> {
    if !shutdown_timeout_s.is_finite() || shutdown_timeout_s<=0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("shutdown timeout must be positive and finite"));
    }
    let deadline=std::time::Duration::try_from_secs_f64(shutdown_timeout_s)
        .map_err(|_|pyo3::exceptions::PyValueError::new_err("shutdown timeout exceeds timer range"))?;
    let client=omni_flow_data_flow_v2::sdk::bridge::ClientBridge::new(
        omni_native_runtime::bindings::service_abi::import_capsule(memory)?);
    client.require_native_framework("Role dependency observation",false)
        .map_err(pyo3::exceptions::PyTypeError::new_err)?;
    // One-time binding may synchronously negotiate, with the GIL released.
    py.without_gil(||omni_native_runtime::task::block_on(client.require_disconnect_observation()))
        .map_err(|error|PyRuntimeError::new_err(error.to_string()))?;
    let dispatcher=dispatcher.sender()?;
    crate::python_execution::future_to_python(py,async move {
        let disconnected=client.wait_disconnect().await
            .map_err(|error|crate::Error::Runtime(format!("native dependency observation failed: {error}")))?;
        if !disconnected {return Ok(serde_json::Value::Null);}
        eprintln!("Role dependency loss confirmed: original MM owner disconnected; pid={} cleanup_timeout_s={shutdown_timeout_s}",std::process::id());
        // A failed cleanup RPC is not evidence of physical drain. Terminating
        // this process lets the launcher establish the full process fence.
        let capture=dispatcher.call_value(move |py| {
            let plan=lost.call0(py)?.extract::<PyRef<role_close::PythonRoleClosePlan>>(py)?.clone();
            PythonRoleShutdown {state:plan.shutdown.clone()}.start_close(&plan,true)
        });
        let completion=omni_native_runtime::io::submit(async move {
            tokio::time::timeout(deadline,async move {
                let flight=capture?.await.ok_or_else(||"dependency close binding stopped".to_string())?
                    .map_err(|e|e.to_string())?;
                flight.await.map_err(|error|error.to_string())
            }).await
        });
        match completion {
            Ok(completion)=>match completion.await {
                Some(Ok(Ok(())))=>{},
                result=>eprintln!("Role dependency-loss cleanup result: {result:?}"),
            },
            Err(error)=>eprintln!("Role dependency-loss cleanup timer unavailable: {error}"),
        }
        eprintln!("Role exiting after confirmed MM dependency loss: pid={} exit_code=70",std::process::id());
        std::process::exit(70)
    })
}
