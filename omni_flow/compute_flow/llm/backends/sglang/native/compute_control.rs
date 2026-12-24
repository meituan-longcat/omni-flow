//! Native admission and terminal receipts on the original Registry owner.
//! Startup binds one versioned service; per-request framework execution never
//! enters Python reserve/prepare/poll/terminal adapters.
#[path="compute_control/native_request.rs"]
pub(crate) mod native_request;
#[cfg(target_os = "linux")]
#[path="compute_control/scheduler_admission.rs"]
pub(crate) mod scheduler_admission;
#[cfg(target_os = "linux")]
#[path="compute_control/scheduler_binding.rs"]
pub(crate) mod scheduler_binding;
#[cfg(target_os = "linux")]
#[path="compute_control/scheduler_rpc.rs"]
pub(crate) mod scheduler_rpc;
use crate::{
    client::Client,
    retained_forward::{self, Registry},
};
use omni_native_runtime::bindings::async_loop::{
    NativeObservation, NativeProgress, NativeRetainedProjection,
};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, Weak},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Preparing,
    Active,
    Closing,
    Terminal,
    Unknown,
}
struct Entry {
    #[cfg(target_os = "linux")]
    scheduler: Option<scheduler_binding::RequestProjection>,
    rid: String,
    group: Option<(String, String)>,
    phase: Phase,
    unknown: Option<String>,
    aborted: bool,
    physical_ok: bool,
    terminal_observed: bool,
    observation: Option<NativeObservation>,
    request_state: Option<Arc<retained_forward::request_state::PreparedRequestState>>,
    // Revocation ownership is reserved with this Entry, before asynchronous
    // preparation can install request_state. No second resource registry.
    native_history_readers: Vec<native_request::HistoryReaderIdentity>,
    native_ready: Option<native_request::ReadyReceipt>,
    native_ready_observation: Option<NativeObservation>,
    native_terminal: Option<native_request::TerminalReceipt>,
    native_primary: Vec<crate::sequence_cleanup::Failure>,
}
impl Entry {
    fn record_numerical_failure(&mut self,
        request: &retained_forward::request_state::PreparedRequestState,
        diagnostic: &str) -> omni_flow_data_flow_v2::types::Result<()> {
        use omni_flow_data_flow_v2::types::DataFlowError;
        if !self.request_state.as_ref().is_some_and(|original| std::ptr::eq(original.as_ref(), request))
            || self.phase == Phase::Terminal {
            return Err(DataFlowError::Stale("numerical failure does not match live generation Entry".into()));
        }
        self.native_primary.push(DataFlowError::Invalid(format!("numerical execution failed: {diagnostic}")).into());
        Ok(())
    }
}
struct State {
    // Exactly one startup-bound intake channel uses the existing capacity
    // ledger; this is not another reservation or pending request registry.
    scheduler_bound: bool,
    next: u64,
    accepting: bool,
    entries: BTreeMap<u64, Entry>,
}
impl State {
    fn check_scheduler_channel(&self,scheduler:bool)->omni_flow_data_flow_v2::types::Result<()> {
        if self.scheduler_bound!=scheduler {
            return Err(omni_flow_data_flow_v2::types::DataFlowError::Invalid(
                "generation admission/retirement channel differs from its startup binding".into()));
        }
        Ok(())
    }
}

pub(crate) struct Owner {
    pid: u32,
    thread: std::thread::ThreadId,
    capacity: usize,
    registry: Arc<Registry>,
    client: Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    completions: Arc<crate::completion::Worker>,
    launch: std::sync::OnceLock<Arc<native_request::OwnedLaunch>>,
    terminal_budget: omni_native_runtime::io::Semaphore,
    progress: NativeProgress,
    retention: Mutex<Option<NativeRetainedProjection>>,
    state: Mutex<State>,
}
/// Whole-value capture is required: assigning a captured bool field can leave
/// the Drop guard outside an async move body under Rust 2021 disjoint capture.
/// This stack-only guard also permits protocol tests without inventing MM IO.
struct Accepted<F: FnOnce()> {
    abandon: Option<F>,
}
impl<F: FnOnce()> Accepted<F> {
    fn new(abandon: F) -> Self {
        Self {
            abandon: Some(abandon),
        }
    }
    fn confirm(mut self) {
        // Drop the closure without invoking it, outside any owner state lock.
        drop(self.abandon.take());
    }
}
impl<F: FnOnce()> Drop for Accepted<F> {
    fn drop(&mut self) {
        if let Some(abandon) = self.abandon.take() {
            abandon();
        }
    }
}
fn accepted(owner: Arc<Owner>, id: u64, observation: NativeObservation) -> Accepted<impl FnOnce()> {
    Accepted::new(move || {
        owner.unknown(
            id,
            "native compute observation stopped before confirmation".into(),
        );
        let _ = observation.signal();
    })
}

impl Drop for Owner {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            // Inherited resources are never closed by a fork child.
            std::mem::forget(std::mem::take(
                &mut self
                    .state
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .entries,
            ));
        }
    }
}
impl Owner {
    fn check(&self) -> PyResult<()> {
        if self.pid != std::process::id() || self.thread != std::thread::current().id() {
            return Err(PyRuntimeError::new_err(
                "compute control belongs to original scheduler thread/process",
            ));
        }
        Ok(())
    }
    pub(crate) fn record_numerical_failure(&self, id: u64,
        request: &retained_forward::request_state::PreparedRequestState,
        diagnostic: &str) -> omni_flow_data_flow_v2::types::Result<()> {
        use omni_flow_data_flow_v2::types::DataFlowError;
        if self.pid != std::process::id() {
            return Err(DataFlowError::Invalid("generation owner inherited across fork".into()));
        }
        let mut state = self.state.lock().unwrap();
        let entry = state.entries.get_mut(&id)
            .ok_or_else(|| DataFlowError::Stale("original generation Entry retired".into()))?;
        entry.record_numerical_failure(request, diagnostic)
    }

    pub(crate) fn record_settled_input_failure(&self,id:u64,
        request:&retained_forward::request_state::PreparedRequestState,
        failure:&crate::sequence_cleanup::Failure)->omni_flow_data_flow_v2::types::Result<()> {
        use omni_flow_data_flow_v2::types::DataFlowError;
        failure.native_only()?;
        if self.pid!=std::process::id() {return Err(DataFlowError::Invalid("generation owner inherited across fork".into()));}
        let mut state=self.state.lock().unwrap();
        let entry=state.entries.get_mut(&id).ok_or_else(||DataFlowError::Stale("original generation Entry retired".into()))?;
        if !entry.request_state.as_ref().is_some_and(|original|std::ptr::eq(original.as_ref(),request))
            || matches!(entry.phase,Phase::Terminal|Phase::Unknown) {
            return Err(DataFlowError::Stale("settled input failure does not match live generation Entry".into()));
        }
        entry.native_primary.push(failure.clone());
        Ok(())
    }
    pub(crate) fn settled_input_failure_diagnostic(&self,id:u64,
        request:&retained_forward::request_state::PreparedRequestState)->omni_flow_data_flow_v2::types::Result<Option<String>> {
        use omni_flow_data_flow_v2::types::DataFlowError;
        if self.pid!=std::process::id() {return Err(DataFlowError::Invalid("generation owner inherited across fork".into()));}
        let state=self.state.lock().unwrap();
        let entry=state.entries.get(&id).ok_or_else(||DataFlowError::Stale("original generation Entry retired".into()))?;
        if !entry.request_state.as_ref().is_some_and(|original|std::ptr::eq(original.as_ref(),request)) || entry.phase==Phase::Unknown {
            return Err(DataFlowError::Quarantined("input diagnostic lacks matching confirmed original Entry".into()));
        }
        for failure in &entry.native_primary {failure.native_only()?;}
        Ok((!entry.native_primary.is_empty()).then(||entry.native_primary.iter().map(crate::sequence_cleanup::Failure::diagnostic_owned).collect::<Vec<_>>().join("; ")))
    }
    pub(crate) fn request_unsuccessful_owned(&self,id:u64,
        request:&retained_forward::request_state::PreparedRequestState)->omni_flow_data_flow_v2::types::Result<bool> {
        use omni_flow_data_flow_v2::types::DataFlowError;
        if self.pid!=std::process::id() {return Err(DataFlowError::Quarantined("generation owner inherited across fork".into()));}
        let state=self.state.lock().unwrap();
        let entry=state.entries.get(&id).ok_or_else(||DataFlowError::Stale("original generation Entry retired".into()))?;
        if !entry.request_state.as_ref().is_some_and(|original|std::ptr::eq(original.as_ref(),request)) {
            return Err(DataFlowError::Quarantined("terminal checkpoint differs from original request Entry".into()));
        }
        if entry.unknown.is_some() || entry.phase==Phase::Unknown {
            return Err(DataFlowError::Quarantined("original terminal checkpoint owner is unconfirmed".into()));
        }
        Ok(entry.aborted || !entry.native_primary.is_empty())
    }

    pub(crate) fn request_atomic_group(&self,id:u64,
        request:&retained_forward::request_state::PreparedRequestState)->omni_flow_data_flow_v2::types::Result<Option<(String,String)>> {
        use omni_flow_data_flow_v2::types::DataFlowError;
        if self.pid!=std::process::id() {return Err(DataFlowError::Invalid("generation owner inherited across fork".into()));}
        let state=self.state.lock().unwrap();
        let entry=state.entries.get(&id).ok_or_else(||DataFlowError::Stale("original generation Entry retired".into()))?;
        if !entry.request_state.as_ref().is_some_and(|original|std::ptr::eq(original.as_ref(),request)) {
            return Err(DataFlowError::Stale("atomic group does not match original request".into()));
        }
        Ok(entry.group.clone())
    }

    fn unknown(&self, id: u64, message: String) {
        if self.pid != std::process::id() {
            return;
        }
        if let Some(entry) = self.state.lock().unwrap().entries.get_mut(&id) {
            entry.phase = Phase::Unknown;
            // A later observer/transport consequence cannot replace the
            // original physical-completion diagnostic on this same owner.
            entry.unknown.get_or_insert(message);
        }
        self.registry.changed.notify_waiters();
    }
    fn release_projection_if_empty(&self) -> PyResult<()> {
        let retained = {
            let state = self.state.lock().unwrap();
            // A bound startup service keeps its original delivery root until close.
            // Native admission must never reacquire a Python root per request.
            if !state.entries.is_empty() || self.launch.get().is_some() && state.accepting {
                return Ok(());
            }
            self.retention.lock().unwrap().take()
        };
        if let Some(retained) = retained {
            retained
                .release_after_drain_owned()
                .map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }
}
#[pyclass(name = "NativeComputeControl")]
pub(crate) struct NativeComputeControl {
    owner: Arc<Owner>,
}
impl NativeComputeControl {
    pub(crate) fn native_owner(&self) -> Arc<Owner> {
        self.owner.clone()
    }
}
#[pymethods]
impl NativeComputeControl {
    #[new]
    #[pyo3(signature=(client,progress,capacity=4096))]
    fn new(client: &Client, progress: &Bound<'_, PyAny>, capacity: usize) -> PyResult<Self> {
        client.inner.owner().map_err(crate::client::error)?;
        let progress = omni_native_runtime::bindings::async_loop::native_progress(progress)?;
        if capacity == 0 || capacity > u32::MAX as usize {
            return Err(PyRuntimeError::new_err(
                "positive bounded active-request capacity required",
            ));
        }
        let registry = &client.retained_forwards;
        let owner = Arc::new(Owner {
            pid: std::process::id(),
            thread: std::thread::current().id(),
            capacity,
            registry: registry.clone(),
            client: client.inner.clone(),
            completions: client.completions.clone(),
            launch: std::sync::OnceLock::new(),
            terminal_budget: omni_native_runtime::io::Semaphore::new(
                crate::client::NATIVE_IO_CONCURRENCY,
            ),
            progress,
            retention: Mutex::new(None),
            state: Mutex::new(State {
                scheduler_bound: false,
                next: 1,
                accepting: true,
                entries: Default::default(),
            }),
        });
        {
            let mut observers = registry.compute_observers.lock();
            observers.retain(|_, owner| owner.strong_count() != 0);
            if observers
                .get(&owner.thread)
                .and_then(Weak::upgrade)
                .is_some()
            {
                return Err(PyRuntimeError::new_err(
                    "scheduler already has original registry compute observer",
                ));
            }
            observers.insert(owner.thread, Arc::downgrade(&owner));
        }
        Ok(Self { owner })
    }

    /// Startup-only numerical topology binding. Request execution thereafter
    /// enters through the original Owner's native service, never these Python
    /// reserve/prepare/snapshot adapters.
    #[pyo3(signature=(client,worker_binding_json,actual_streams,compute_device=None,compute_stream=0,resources=None))]
    fn bind_generation(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        client: &Client,
        worker_binding_json: &str,
        actual_streams: Vec<(u32, u64)>,
        compute_device: Option<String>,
        compute_stream: u64,
        resources: Option<crate::resources::NativeResources>,
    ) -> PyResult<()> {
        let control = slf.borrow();
        control.owner.check()?;
        if !Arc::ptr_eq(&control.owner.registry, &client.retained_forwards) {
            return Err(PyRuntimeError::new_err(
                "generation launch uses another Registry",
            ));
        }
        let worker_binding_json = worker_binding_json.to_owned();
        let launch = py
            .without_gil(|| {
                let binding: crate::request_plan::WorkerBinding =
                    serde_json::from_str(&worker_binding_json)
                        .map_err(omni_flow_data_flow_v2::types::DataFlowError::from)?;
                let context = compute_device
                    .as_deref()
                    .map(|device| {
                        retained_forward::request_workers::ComputeContext::new_owned(
                            &binding,
                            device,
                            compute_stream,
                        )
                    })
                    .transpose()?;
                native_request::OwnedLaunch::capture(
                    client,
                    binding,
                    actual_streams,
                    context,
                    resources.as_ref(),
                )
            })
            .map_err(crate::client::error)?;
        if control.owner.retention.lock().unwrap().is_none() {
            let retained = control
                .owner
                .progress
                .retain_projection(slf.clone().unbind().into_any())?;
            *control.owner.retention.lock().unwrap() = Some(retained);
        }
        let bound = control
            .owner
            .bind_launch_owned(launch)
            .map_err(crate::client::error);
        if bound.is_err() {
            control.owner.release_projection_if_empty()?;
        }
        bound
    }

    /// Startup export of the exact original owner, not a new command index.
    fn export_generation_service<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyCapsule>> {
        self.owner.check()?;
        if self.owner.launch.get().is_none() || self.owner.retention.lock().unwrap().is_none() {
            return Err(PyRuntimeError::new_err(
                "bind original generation launch before service export",
            ));
        }
        pyo3::types::PyCapsule::new_with_destructor(
            py,
            native_request::export(self.owner.clone()),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service, _| omni_native_runtime::bindings::service_abi::drop_capsule_service(service),
        )
    }

    /// Necessary numerical parameter binding only. The native transport must
    /// already have awaited Ready. No prepare, claim, resource poll or IO runs.
    fn generation_projection(
        &self,
        id: u64,
    ) -> PyResult<retained_forward::request_preparation::NativePreparedRequest> {
        self.owner.check()?;
        let request = {
            let state = self.owner.state.lock().unwrap();
            let entry = state
                .entries
                .get(&id)
                .ok_or_else(|| PyRuntimeError::new_err("original generation Entry retired"))?;
            if entry.native_ready.is_none()
                || entry.phase != Phase::Active
                || entry.aborted
                || entry.unknown.is_some()
            {
                return Err(PyRuntimeError::new_err(
                    "native generation is not admitted for numerical binding",
                ));
            }
            entry
                .request_state
                .clone()
                .filter(|request| request.preparation_succeeded())
                .ok_or_else(|| {
                    PyRuntimeError::new_err(
                        "original generation preparation failed or has no state",
                    )
                })?
        };
        Ok(retained_forward::request_preparation::NativePreparedRequest { state: request })
    }

    /// Shutdown-only local guard. It never drives or substitutes a terminal.
    fn close(&self) -> PyResult<()> {
        self.owner.check()?;
        {
            let mut state = self.owner.state.lock().unwrap();
            if !state.entries.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "compute observer must drain original requests before close",
                ));
            }
            state.accepting = false;
        }
        self.owner.release_projection_if_empty()
    }
    #[getter]
    fn active_requests(&self) -> PyResult<usize> {
        self.owner.check()?;
        Ok(self.owner.state.lock().unwrap().entries.len())
    }
}

#[cfg(test)]
mod accepted_tests {
    use super::Accepted;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    #[test]
    fn unpolled_future_drop_marks_the_accepted_observation() {
        let abandoned = Arc::new(AtomicUsize::new(0));
        let observed = abandoned.clone();
        let guard = Accepted::new(move || {
            observed.fetch_add(1, Ordering::SeqCst);
        });
        let future = async move {
            guard.confirm();
        };
        assert_eq!(abandoned.load(Ordering::SeqCst), 0);
        drop(future);
        assert_eq!(abandoned.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn confirmed_success_captures_the_whole_guard_until_completion() {
        let abandoned = AtomicUsize::new(0);
        let guard = Accepted::new(|| {
            abandoned.fetch_add(1, Ordering::SeqCst);
        });
        let future = async move {
            guard.confirm();
            19
        };
        assert_eq!(abandoned.load(Ordering::SeqCst), 0);
        assert_eq!(omni_native_runtime::task::block_on(future), 19);
        assert_eq!(abandoned.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn confirmed_error_result_is_not_an_abandoned_observation() {
        let abandoned = AtomicUsize::new(0);
        let guard = Accepted::new(|| {
            abandoned.fetch_add(1, Ordering::SeqCst);
        });
        let future = async move {
            guard.confirm();
            Err::<(), _>("known operation failure")
        };
        assert_eq!(abandoned.load(Ordering::SeqCst), 0);
        assert_eq!(
            omni_native_runtime::task::block_on(future),
            Err("known operation failure")
        );
        assert_eq!(abandoned.load(Ordering::SeqCst), 0);
    }
}

#[cfg(test)]
mod numerical_failure_tests {
    use super::*;
    use crate::{request_plan::{RequestPlan,WorkerBinding},retained_forward::request_state::PreparedRequestState};
    fn request(registry:&Arc<Registry>)->Arc<PreparedRequestState> {
        let plan=RequestPlan::parse(serde_json::json!({"prefill_len":0}).as_object().unwrap(),
            &WorkerBinding {rank:0,page_size:64,kv_pools:vec![],kv_enabled:false,
                tp_size:1,attn_tp_size:1,default_cuda_ordinal:0}).unwrap();
        PreparedRequestState::new(registry,Arc::new(plan))
    }
    #[test]
    fn closing_records_exact_request_failure_without_authorizing_drain() {
        let registry=Arc::new(Registry::default());
        let original=request(&registry);
        let other=request(&registry);
        let mut entry=Entry {#[cfg(target_os="linux")] scheduler:None,
            rid:"transport".into(),group:None,phase:Phase::Closing,
            unknown:None,aborted:false,physical_ok:false,terminal_observed:false,
            observation:None,request_state:Some(original.clone()),native_history_readers:vec![],native_ready:None,
            native_ready_observation:None,native_terminal:None,native_primary:vec![]};
        assert!(entry.record_numerical_failure(&other,"wrong request").is_err());
        assert!(entry.native_primary.is_empty());
        entry.record_numerical_failure(&original,"late numerical failure").unwrap();
        assert_eq!(entry.native_primary.len(),1);
        entry.native_primary[0].native_only().unwrap();
        assert!(entry.native_primary[0].diagnostic_owned().contains("late numerical failure"));
        assert!(!entry.physical_ok);
        assert!(!entry.terminal_observed);
        assert!(entry.phase==Phase::Closing);
        entry.phase=Phase::Terminal;
        assert!(entry.record_numerical_failure(&original,"after drain").is_err());
        assert_eq!(entry.native_primary.len(),1);
    }
}
