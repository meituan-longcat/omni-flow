//! SGLang numerical/scheduler hook over the ORIGINAL compute-control entries.
//! Generation resource algorithms do not call InputPreparation Python methods.
//! RPC management is still the separately recorded AsyncSchedulerRpc migration
//! remainder; this class deliberately advertises no NATIVE service contract.
#[path="generation_egress.rs"]
mod generation_egress;
#[path="numerical_slot_release.rs"]
mod numerical_slot_release;
#[path="transport_cleanup.rs"]
mod transport_cleanup;
use numerical_slot_release::NativeNumericalSlotRelease;

use super::{
    native_request,
    scheduler_admission::{self, Decision, Member, Observation, Stage},
    NativeComputeControl, Owner, Phase,
};
use crate::retained_forward::{
    request_preparation::NativePreparedRequest, request_state::PreparedRequestState,
};
use omni_flow_llm_engine::generation_protocol::Identity;
use omni_flow_data_flow_v2::types::{DataFlowError, Result as NativeResult};
use omni_native_runtime::{
    bindings::python::PythonBoundary as _, torch_collective::Identity as GroupIdentity,
};
use pyo3::{
    exceptions::{PyAttributeError, PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyCapsule, PyDict, PyList},
};
use serde_json::{Map, Value};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

/// Required numerical references only. Resources, failures and receipts remain
/// in the containing Entry. All Py decrefs occur after releasing Owner.state.
pub(super) struct RequestProjection {
    transport: Py<PyAny>,
    numerical: Option<Py<PyAny>>,
    order: u64,
    prefill_tokens: usize,
    admitted: bool,
    terminal_delivered: bool,
    rejection: Option<Py<PyAny>>,
    first_logged: bool,
    delivery: bool,
    failure_delivery: Option<generation_egress::Delivery>,
    binding: Option<omni_flow_llm_engine::generation_protocol::Failure>,
    binding_done: bool,
}
impl RequestProjection {
    pub(super) fn binding_observation(&self) -> Observation {
        match &self.binding {
            Some(failure) => Observation::PreparationFailed {
                failure: failure.clone(),
            },
            None if self.binding_done => Observation::Bound,
            None => Observation::Pending,
        }
    }
    pub(super) fn delivery_observation(&self) -> Observation {
        if self.delivery {
            Observation::Delivered
        } else {
            Observation::Pending
        }
    }
}
/// The original Entry iterator, not a local sender flag, defines membership.
/// Every stage uses this exact ordering until actual all-rank retirement.
fn ordered_live_cohort<'a>(rows: impl Iterator<Item=(Member, &'a RequestProjection)>) -> Vec<Member> {
    let mut rows=rows.map(|(member,row)|(row.order,member)).collect::<Vec<_>>();
    rows.sort_unstable_by_key(|(order,_)|*order);
    rows.into_iter().map(|(_,member)|member).collect()
}
enum CheckpointInput {
    Input {errors:Vec<Option<String>>,local_failure:Option<String>,abort:Option<String>,phase:scheduler_admission::InputPhase},
    Observation {
        stage: Stage,
        prefill_batch_release: Option<bool>,
    },
    Intake {
        errors: Vec<String>,
    },
    IntakeRows {errors:Vec<Option<scheduler_admission::intake_rows::Rejection>>,available:usize},
    Publication {
        errors: Vec<String>,
        local_failure: Option<String>,
    },
}
enum CheckpointOutput {
    IntakeRows(Vec<Option<scheduler_admission::intake_rows::Rejection>>),
    Input(scheduler_admission::InputOutcome),
    Observation(Vec<Decision>),
    Publication(Vec<Vec<String>>),
}
enum Agreement {
    Singleton,
    Distributed(scheduler_admission::SchedulerAdmission),
}
#[pyclass(name = "NativeGenerationScheduler")]
pub(crate) struct NativeGenerationScheduler {
    owner: Arc<Owner>,
    // Weak Python locators prevent scheduler->bridge->scheduler cycles. They
    // do not grant compute/resource access and are upgraded only with the GIL.
    scheduler: Py<PyAny>,
    rpc_bridge: Py<PyAny>,
    native_rpc: super::scheduler_rpc::Binding,
    generation_sender: generation_egress::Sender,
    transport_cleanup: Arc<transport_cleanup::TransportCleanup>,
    numerical_slots: Option<Py<NativeNumericalSlotRelease>>,
    pub(crate) physical_failure_types: Arc<omni_native_runtime::bindings::errors::PhysicalFailureTypes>,
    participants: Value,
    agreement: Mutex<Option<Agreement>>,
    sequence: AtomicU64,
    next_order: AtomicU64,
    group_rank: usize,
    freshly_admitted: Mutex<Vec<u64>>,
    freshly_closing: Mutex<Vec<u64>>,
    intake_ready_wait: std::time::Duration,
    prefill_batch_max_wait: std::time::Duration,
    prefill_batch_min_tokens: usize,
    prefill_batch_deadline: Mutex<Option<std::time::Instant>>,
}
const DEFAULT_INTAKE_READY_WAIT_MS: u64 = crate::hyperparams::DEFAULT_INTAKE_READY_WAIT_MS;
const MAX_INTAKE_READY_WAIT_MS: u64 = crate::hyperparams::MAX_INTAKE_READY_WAIT_MS;
const DEFAULT_PREFILL_BATCH_MAX_WAIT_MS: u64 = crate::hyperparams::DEFAULT_PREFILL_BATCH_MAX_WAIT_MS;
const MAX_PREFILL_BATCH_MAX_WAIT_MS: u64 = crate::hyperparams::MAX_PREFILL_BATCH_MAX_WAIT_MS;
const DEFAULT_PREFILL_BATCH_MIN_TOKENS: usize = crate::hyperparams::DEFAULT_PREFILL_BATCH_MIN_TOKENS;

fn configured_prefill_batch_max_wait(explicit_ms: Option<u64>) -> PyResult<std::time::Duration> {
    if let Some(ms) = explicit_ms {
        if ms > MAX_PREFILL_BATCH_MAX_WAIT_MS {
            return Err(PyValueError::new_err(format!(
                "prefill_batch_max_wait_ms exceeds {MAX_PREFILL_BATCH_MAX_WAIT_MS} ms: {ms}"
            )));
        }
        return Ok(std::time::Duration::from_millis(ms));
    }
    match std::env::var("OMNI_FLOW_PREFILL_BATCH_MAX_WAIT_MS") {
        Ok(raw) => {
            let trimmed = raw.trim();
            let ms = trimmed.parse::<u64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "OMNI_FLOW_PREFILL_BATCH_MAX_WAIT_MS must be an unsigned integer in 0..={MAX_PREFILL_BATCH_MAX_WAIT_MS}, got {raw:?}"
                ))
            })?;
            if ms > MAX_PREFILL_BATCH_MAX_WAIT_MS {
                return Err(PyValueError::new_err(format!(
                    "OMNI_FLOW_PREFILL_BATCH_MAX_WAIT_MS exceeds {MAX_PREFILL_BATCH_MAX_WAIT_MS} ms: {ms}"
                )));
            }
            Ok(std::time::Duration::from_millis(ms))
        }
        Err(std::env::VarError::NotPresent) => {
            Ok(std::time::Duration::from_millis(DEFAULT_PREFILL_BATCH_MAX_WAIT_MS))
        }
        Err(std::env::VarError::NotUnicode(_)) => Err(PyValueError::new_err(
            "OMNI_FLOW_PREFILL_BATCH_MAX_WAIT_MS must be valid UTF-8",
        )),
    }
}

fn configured_prefill_batch_min_tokens(explicit: Option<usize>) -> PyResult<usize> {
    if let Some(tokens) = explicit {
        if tokens == 0 {
            return Err(PyValueError::new_err(
                "prefill_batch_min_tokens must be a positive integer",
            ));
        }
        return Ok(tokens);
    }
    match std::env::var("OMNI_FLOW_PREFILL_BATCH_MIN_TOKENS") {
        Ok(raw) => {
            let trimmed = raw.trim();
            let tokens = trimmed.parse::<usize>().map_err(|_| {
                PyValueError::new_err(format!(
                    "OMNI_FLOW_PREFILL_BATCH_MIN_TOKENS must be a positive integer, got {raw:?}"
                ))
            })?;
            if tokens == 0 {
                return Err(PyValueError::new_err(
                    "OMNI_FLOW_PREFILL_BATCH_MIN_TOKENS must be a positive integer",
                ));
            }
            Ok(tokens)
        }
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_PREFILL_BATCH_MIN_TOKENS),
        Err(std::env::VarError::NotUnicode(_)) => Err(PyValueError::new_err(
            "OMNI_FLOW_PREFILL_BATCH_MIN_TOKENS must be valid UTF-8",
        )),
    }
}

fn request_prefill_tokens(request: &Bound<'_, PyAny>, metadata: &Map<String, Value>) -> usize {
    let total = metadata
        .get("prefill_len")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .or_else(|| {
            request
                .getattr("input_ids")
                .ok()
                .and_then(|ids| ids.len().ok())
        })
        .unwrap_or(1);
    let cached = metadata
        .get("cached_len")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    total.saturating_sub(cached).max(1)
}

fn configured_intake_ready_wait(explicit_ms: Option<u64>) -> PyResult<std::time::Duration> {
    if let Some(ms) = explicit_ms {
        if ms > MAX_INTAKE_READY_WAIT_MS {
            return Err(PyValueError::new_err(format!(
                "intake_ready_wait_ms exceeds {MAX_INTAKE_READY_WAIT_MS} ms: {ms}"
            )));
        }
        return Ok(std::time::Duration::from_millis(ms));
    }
    match std::env::var("OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS") {
        Ok(raw) => {
            let trimmed = raw.trim();
            let ms = trimmed.parse::<u64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS must be an unsigned integer in 0..={MAX_INTAKE_READY_WAIT_MS}, got {raw:?}"
                ))
            })?;
            if ms > MAX_INTAKE_READY_WAIT_MS {
                return Err(PyValueError::new_err(format!(
                    "OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS exceeds {MAX_INTAKE_READY_WAIT_MS} ms: {ms}"
                )));
            }
            Ok(std::time::Duration::from_millis(ms))
        }
        Err(std::env::VarError::NotPresent) => {
            Ok(std::time::Duration::from_millis(DEFAULT_INTAKE_READY_WAIT_MS))
        }
        Err(std::env::VarError::NotUnicode(_)) => Err(PyValueError::new_err(
            "OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS must be valid UTF-8",
        )),
    }
}

pub(super) fn weak(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    unsafe {
        Bound::from_owned_ptr_or_err(
            py,
            pyo3::ffi::PyWeakref_NewRef(value.as_ptr(), std::ptr::null_mut()),
        )
    }
    .map(Bound::unbind)
}
pub(super) fn upgrade<'py>(py: Python<'py>, reference: &Py<PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let value = unsafe { pyo3::ffi::PyWeakref_GetObject(reference.as_ptr()) };
    if value.is_null() || value == unsafe { pyo3::ffi::Py_None() } {
        return Err(PyRuntimeError::new_err(
            "original scheduler binding no longer exists",
        ));
    }
    Ok(unsafe { Bound::from_borrowed_ptr(py, value) })
}
fn info<'py>(request: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let mut raw = request.getattr("input_extra_infos")?;
    if raw.is_none() {
        return Ok(None);
    }
    if let Ok(list) = raw.downcast::<PyList>() {
        if list.is_empty() {
            return Ok(None);
        }
        raw = list.get_item(0)?;
    }
    Ok(Some(raw.downcast_into::<PyDict>()?))
}
fn optional_attr<'py>(
    py: Python<'py>,
    request: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    match request.getattr(name) {
        Ok(value) => Ok(value),
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => Ok(py.None().into_bound(py)),
        Err(error) => Err(error),
    }
}
/// Observe the engine's actual numeric storage without copying token IDs.
/// SGLang uses array('q'); adapters may still provide a built-in list.
/// Buffer acquisition can execute a Python exporter: retain its exceptions as
/// observation failures instead of reclassifying an unknown physical outcome.
fn sampled_output_count(outputs: &Bound<'_, PyAny>) -> PyResult<NativeResult<usize>> {
    if outputs.is_exact_instance_of::<PyList>() {
        return Ok(Ok(outputs.downcast::<PyList>()?.len()));
    }
    // CPython represents an empty array with a sentinel data address which
    // need not satisfy i64 alignment. Its exact built-in type/typecode and
    // length suffice; do not reject a valid zero-output numerical result or
    // suppress a custom exporter's error as an empty-array fallback.
    if crate::retained_forward::request_preparation::is_empty_native_id_array(outputs)? {
        return Ok(Ok(0));
    }
    let buffer = pyo3::buffer::PyBuffer::<i64>::get(outputs)?;
    let format = buffer.format().to_bytes();
    if buffer.dimensions() != 1 || !buffer.is_c_contiguous()
        || (matches!(format.first(), Some(b'>' | b'!')) && cfg!(target_endian="little"))
        || (format.first() == Some(&b'<') && cfg!(target_endian="big")) {
        return Ok(Err(DataFlowError::Invalid(
            "sampled output requires a contiguous one-dimensional native int64 buffer".into())));
    }
    Ok(Ok(buffer.item_count()))
}

/// Only exact built-in numerical values are schema-classified. Python
/// observation errors stay outside this inner Result and are Unknown.
fn terminal_checkpoint_coordinate(
    _py: Python<'_>, request: &Bound<'_, PyAny>, state: &PreparedRequestState,
) -> PyResult<NativeResult<usize>> {
    let outputs = request.getattr("output_ids")?;
    let output_count = match sampled_output_count(&outputs)? {
        Ok(count) => count,
        Err(error) => return Ok(Err(error)),
    };
    // Actual SGLang Req always declares this field (None before EOS). Do
    // not swallow AttributeError from a descriptor and lose its error chain.
    let finished = request.getattr("finished_len")?;
    let generated = if finished.is_none() { output_count } else {
        if !finished.is_exact_instance_of::<pyo3::types::PyInt>() {
            return Ok(Err(DataFlowError::Invalid("finished token count must be an integer".into())));
        }
        let Ok(value) = finished.extract::<usize>() else {
            return Ok(Err(DataFlowError::Invalid("finished token count is outside the native range".into())));
        };
        if value > output_count {
            return Ok(Err(DataFlowError::Invalid("finished token count exceeds actual sampled output".into())));
        }
        value
    };
    Ok(crate::forward_handoff::request_batch::terminal_numerical_end(
        state.plan.prefill_len, state.accepted_end(), generated))
}
// Read only the original Entry. Release its lock before diagnostic formatting
// or writing stderr so observation cannot hold up owner progress or reentrancy.
fn request_boundary(owner:&Owner,id:u64,phase:&str) {
    use omni_flow_llm_engine::generate::GenerateTrace;
    if !GenerateTrace::output_diagnostics_enabled() {return;}
    let value={let state=owner.state.lock().unwrap();state.entries.get(&id).map(|entry|
        (entry.rid.clone(),entry.request_state.as_ref().map(|request|request.plan.prefill_len)))};
    if let Some((rid,input_len))=value {GenerateTrace::request_event(phase,&rid,Some(id),input_len);}
}
fn metadata(
    request: &Bound<'_, PyAny>,
) -> PyResult<(Map<String, Value>, Option<(String, String)>)> {
    let Some(extra) = info(request)? else {
        return Ok((Map::new(), None));
    };
    let mut top = match crate::value::capture(extra.as_any())? {
        Value::Object(fields) => fields,
        _ => return Err(PyRuntimeError::new_err("request metadata must be an object")),
    };
    let group = match top.get("group_name").filter(|value| !value.is_null()) {
        None => {
            if ["group_size", "group_scope"]
                .iter()
                .any(|key| top.get(*key).is_some_and(|v| !v.is_null()))
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "group_size/group_scope requires group_name",
                ));
            }
            None
        }
        Some(value) => {
            let name = value
                .as_str()
                .filter(|value| !value.trim().is_empty())
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("group_name must be a non-empty string")
                })?;
            if top
                .get("group_size")
                .and_then(Value::as_u64)
                .is_none_or(|size| size == 0)
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "group_size must be a positive integer",
                ));
            }
            let session =
                if let Some(scope) = top.get("group_scope").filter(|value| !value.is_null()) {
                    scope.as_str().map(str::to_owned)
                } else {
                    let params = request.getattr("session_params")?;
                    if !params.is_none() {
                        params.getattr("id")?.extract::<Option<String>>()?
                    } else {
                        request.getattr("session_id")?.extract::<Option<String>>()?
                    }
                }
                .filter(|scope| !scope.trim().is_empty())
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "grouped requests require a session or explicit group_scope",
                    )
                })?;
            Some((session, name.to_owned()))
        }
    };
    // capture already owns these protocol values. Move the nested metadata
    // instead of recursively cloning the complete KV/workspace layout again.
    let omni = match top.remove("omni_flow") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(fields)) => fields,
        Some(_) => return Err(PyRuntimeError::new_err("omni_flow request metadata must be an object")),
    };
    Ok((omni, group))
}

/// Local preflight only; this does not reserve capacity or create a request.
fn intake_row_errors(original:&super::State,members:&[Member])->Vec<Option<scheduler_admission::intake_rows::Rejection>> {
    use scheduler_admission::intake_rows::Rejection;
    let mut counts=std::collections::HashMap::new();
    for row in members {*counts.entry(row.identity.rid.as_str()).or_insert(0usize)+=1;}
    members.iter().map(|row| {
        if !original.scheduler_bound || !original.accepting {return Some(Rejection::unavailable("worker has entered terminal resource shutdown"));}
        let Identity{rid,group}=&row.identity;
        if rid.is_empty() || group.as_ref().is_some_and(|(scope,name)|scope.is_empty() || name.is_empty())
            || counts.get(rid.as_str())!=Some(&1) || original.entries.values().any(|entry|&entry.rid==rid) {
            Some(Rejection::invalid(format!("invalid or duplicate generation transport identity: {rid}")))
        }else{None}
    }).collect()
}
fn intake_available(original:&super::State,capacity:usize,next_order:u64)->usize {
    let ids=usize::try_from(u64::MAX-original.next).unwrap_or(usize::MAX);
    let order=usize::try_from(u64::MAX-next_order).unwrap_or(usize::MAX);
    capacity.saturating_sub(original.entries.len()).min(ids).min(order)
}

impl NativeGenerationScheduler {
    /// The original owner atomically closes admission only after every Entry
    /// is gone. Pure numerical teardown cannot race a new generation request.
    /// This changes neither RPC nor completion-port/resource ownership.
    pub(crate) fn quiesce_for_shutdown_owned(&self)->PyResult<()> {
        self.owner.check()?;
        let mut original=self.owner.state.lock().unwrap();
        if !original.entries.is_empty() {
            return Err(PyRuntimeError::new_err("native generation requests must drain before numerical shutdown"));
        }
        original.accepting=false;Ok(())
    }

    fn scheduler<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        upgrade(py, &self.scheduler)
    }
    fn rpc_bridge<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        upgrade(py, &self.rpc_bridge)
    }
    fn locate(&self, request: &Bound<'_, PyAny>) -> PyResult<u64> {
        self.owner.check()?;
        self.owner
            .state
            .lock()
            .unwrap()
            .entries
            .iter()
            .find_map(|(id, entry)| {
                entry
                    .scheduler
                    .as_ref()
                    .filter(|row| {
                        row.transport.as_ptr() == request.as_ptr()
                            || row
                                .numerical
                                .as_ref()
                                .is_some_and(|value| value.as_ptr() == request.as_ptr())
                    })
                    .map(|_| *id)
            })
            .ok_or_else(|| {
                PyRuntimeError::new_err("scheduler request has no exact original Entry projection")
            })
    }
    fn cohort(&self) -> Vec<Member> {
        let state = self.owner.state.lock().unwrap();
        ordered_live_cohort(state.entries.iter().filter_map(|(id, entry)| {
            entry.scheduler.as_ref().map(|row| (Member { id: *id, identity: Identity {
                rid: entry.rid.clone(), group: entry.group.clone(),
            }}, row))
        }))
    }
    fn unadmitted_cohort(&self) -> Vec<Member> {
        let state = self.owner.state.lock().unwrap();
        ordered_live_cohort(state.entries.iter().filter_map(|(id, entry)| {
            entry.scheduler.as_ref().filter(|row| !row.admitted).map(|row| (Member { id: *id, identity: Identity {
                rid: entry.rid.clone(), group: entry.group.clone(),
            }}, row))
        }))
    }

    /// SG's synchronous intake boundary only: the original compute host
    /// observes native sender Futures with GIL released. This is transport
    /// backpressure time, not framework MM work or an asynchronous SG loop.
    fn join_intake_deliveries(&self,py:Python<'_>,receipts:Vec<omni_native_runtime::scheduler_transport::Receipt>)->PyResult<Vec<String>> {
        let host=self.owner.progress.checked_compute_host()?;
        let pending=omni_native_runtime::task::submit_owned(async move {
            let mut failures=vec![];
            for mut receipt in receipts {
                let result=std::future::poll_fn(|cx|match receipt.observe_with_waker(cx.waker()) {
                    Some(result)=>std::task::Poll::Ready(result),None=>std::task::Poll::Pending,
                }).await;
                if let Err(error)=result {failures.push(error.to_string());}
            }
            failures
        }).map_err(PyRuntimeError::new_err)?;
        py.without_gil(||host.observe(pending)).map_err(PyRuntimeError::new_err)?
            .ok_or_else(||PyRuntimeError::new_err("original intake sender receipt absent; acceptance unknown"))
    }
    fn checkpoint(
        &self,
        py: Python<'_>,
        stage: Stage,
        members: Vec<Member>,
    ) -> PyResult<Vec<Decision>> {
        self.checkpoint_with_prefill_release(py, stage, members, None)
    }
    fn checkpoint_with_prefill_release(
        &self,
        py: Python<'_>,
        stage: Stage,
        members: Vec<Member>,
        prefill_batch_release: Option<bool>,
    ) -> PyResult<Vec<Decision>> {
        match self.checkpoint_inner(
            py,
            CheckpointInput::Observation {
                stage,
                prefill_batch_release,
            },
            members,
        )? {
            CheckpointOutput::Observation(rows) => Ok(rows),
            _ => unreachable!("typed original checkpoint output"),
        }
    }
    fn evaluate_leader_prefill_batch_release(&self, members: &[Member]) -> bool {
        if self.prefill_batch_max_wait.is_zero() {
            *self.prefill_batch_deadline.lock().unwrap() = None;
            return true;
        }
        let mut ready_count = 0usize;
        let mut ready_prefill_tokens = 0usize;
        let mut has_failure = false;
        {
            let state = self.owner.state.lock().unwrap();
            for member in members {
                let Some(entry) = state.entries.get(&member.id) else {
                    continue;
                };
                let Some(row) = entry.scheduler.as_ref() else {
                    continue;
                };
                if row.admitted || !row.binding_done {
                    continue;
                }
                ready_count += 1;
                if row.binding.is_some() {
                    has_failure = true;
                } else {
                    let tokens = entry
                        .request_state
                        .as_ref()
                        .map(|rs| rs.plan.prefill_len.saturating_sub(rs.plan.prefix_len).max(1))
                        .unwrap_or(row.prefill_tokens);
                    ready_prefill_tokens = ready_prefill_tokens.saturating_add(tokens);
                }
            }
        }
        if ready_count == 0
            || has_failure
            || ready_prefill_tokens >= self.prefill_batch_min_tokens
        {
            *self.prefill_batch_deadline.lock().unwrap() = None;
            return true;
        }
        let now = std::time::Instant::now();
        let mut deadline = self.prefill_batch_deadline.lock().unwrap();
        let target = *deadline.get_or_insert(now + self.prefill_batch_max_wait);
        if now >= target {
            *deadline = None;
            true
        } else {
            false
        }
    }
    fn checkpoint_inner(
        &self,
        py: Python<'_>,
        input: CheckpointInput,
        members: Vec<Member>,
    ) -> PyResult<CheckpointOutput> {
        self.owner.check()?;
        let host = self.owner.progress.checked_compute_host()?;
        let sequence = self
            .sequence
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                value.checked_add(1)
            })
            .map_err(|_| PyRuntimeError::new_err("scheduler checkpoint sequence exhausted"))?;
        let mut agreement = self.agreement.lock().unwrap().take().ok_or_else(|| {
            PyRuntimeError::new_err(
                "original scheduler checkpoint already in flight or unconfirmed",
            )
        })?;
        let owner = self.owner.clone();
        let result = match &mut agreement {
            Agreement::Singleton => match input {
                CheckpointInput::Input {
                    errors,
                    local_failure,
                    abort,
                    phase,
                } => scheduler_admission::singleton_input_owned(
                    &owner,
                    sequence,
                    &members,
                    errors,
                    local_failure,
                    abort,
                    phase,
                )
                .map(CheckpointOutput::Input),
                CheckpointInput::IntakeRows { errors, available } => {
                    scheduler_admission::intake_rows::singleton_rows(
                        &owner, sequence, &members, errors, available,
                    )
                    .map(CheckpointOutput::IntakeRows)
                }
                CheckpointInput::Intake { errors } => {
                    scheduler_admission::singleton_intake_owned(&owner, sequence, &members, errors)
                        .map(CheckpointOutput::Publication)
                }
                CheckpointInput::Observation {
                    stage,
                    prefill_batch_release,
                } => scheduler_admission::singleton_checkpoint_owned(
                    &owner,
                    sequence,
                    stage,
                    &members,
                    prefill_batch_release,
                )
                .map(CheckpointOutput::Observation),
                CheckpointInput::Publication {
                    errors,
                    local_failure,
                } => scheduler_admission::singleton_publication_owned(
                    &owner,
                    sequence,
                    &members,
                    errors,
                    local_failure,
                )
                .map(CheckpointOutput::Publication),
            },
            Agreement::Distributed(driver) => py.without_gil(|| match input {
                CheckpointInput::Input {
                    errors,
                    local_failure,
                    abort,
                    phase,
                } => driver
                    .input_owned(
                        &host,
                        sequence,
                        &members,
                        errors,
                        local_failure,
                        abort,
                        phase,
                    )
                    .map(CheckpointOutput::Input),
                CheckpointInput::IntakeRows { errors, available } => driver
                    .intake_rows_owned(&host, sequence, &members, errors, available)
                    .map(CheckpointOutput::IntakeRows),
                CheckpointInput::Intake { errors } => driver
                    .intake_owned(&host, sequence, &members, errors)
                    .map(CheckpointOutput::Publication),
                CheckpointInput::Observation {
                    stage,
                    prefill_batch_release,
                } => driver
                    .checkpoint_owned(&host, sequence, stage, &members, prefill_batch_release)
                    .map(CheckpointOutput::Observation),
                CheckpointInput::Publication {
                    errors,
                    local_failure,
                } => driver
                    .publication_owned(&host, sequence, &members, errors, local_failure)
                    .map(CheckpointOutput::Publication),
            }),
        };
        *self.agreement.lock().unwrap() = Some(agreement);
        result.map_err(crate::client::error)
    }
    /// Only the actual numerical batch supplies these same-state references.
    /// No rid lookup, Python request map, replacement group or extra collective
    /// queue participates. The caller must complete this checkpoint before any
    /// later SG operation on the original CPU ProcessGroup.
    fn numerical_members(&self,states:&[Arc<PreparedRequestState>])->(Vec<Member>,Option<String>) {
        let result = {
            let owner = self.owner.state.lock().unwrap();
            let mut members = Vec::with_capacity(states.len());
            let mut failure = None;
            for state in states {
                match owner.entries.iter().find(|(_, entry)| {
                    entry
                        .request_state
                        .as_ref()
                        .is_some_and(|original| Arc::ptr_eq(original, state))
                }) {
                    Some((id, entry)) => {
                        if entry.phase != Phase::Active || entry.aborted || entry.unknown.is_some()
                        {
                            failure.get_or_insert_with(|| {
                                "original numerical cohort is no longer active".to_string()
                            });
                        }
                        members.push(Member {
                            id: *id,
                            identity: Identity {
                                rid: entry.rid.clone(),
                                group: entry.group.clone(),
                            },
                        });
                    }
                    None => {
                        failure.get_or_insert_with(|| {
                            "numerical publication has no original Entry".to_string()
                        });
                    }
                }
            }
            (members, failure)
        };
        result
    }
    pub(crate) fn input_agreement_owned(&self,py:Python<'_>,states:&[Arc<PreparedRequestState>],errors:Vec<Option<String>>)->PyResult<Vec<Vec<String>>> {
        self.input_stage_agreement_owned(py,states,errors,None,None).map(|outcome|outcome.rows)
    }
    /// Same original checkpoint: ordinary whole-stage failures agree an abort;
    /// physical uncertainty separately retains the original cohort Unknown.
    pub(crate) fn input_stage_agreement_owned(&self,py:Python<'_>,states:&[Arc<PreparedRequestState>],errors:Vec<Option<String>>,stage_failure:Option<String>,abort:Option<String>)->PyResult<scheduler_admission::InputOutcome> {
        self.numerical_stage_agreement_owned(py,states,errors,stage_failure,abort,scheduler_admission::InputPhase::Inputs)
    }
    pub(crate) fn numerical_preparation_agreement_owned(&self,py:Python<'_>,states:&[Arc<PreparedRequestState>],physical:Option<String>,abort:Option<String>)->PyResult<scheduler_admission::InputOutcome> {
        self.numerical_stage_agreement_owned(py,states,vec![None;states.len()],physical,abort,scheduler_admission::InputPhase::NumericalPreparation)
    }
    fn numerical_stage_agreement_owned(&self,py:Python<'_>,states:&[Arc<PreparedRequestState>],errors:Vec<Option<String>>,stage_failure:Option<String>,abort:Option<String>,phase:scheduler_admission::InputPhase)->PyResult<scheduler_admission::InputOutcome> {
        self.owner.check()?;
        let (members,local_failure)=self.numerical_members(states);
        let local_failure=match (local_failure,stage_failure) {
            (Some(owner),Some(stage))=>Some(format!("{owner}; {stage}")),
            (owner,stage)=>owner.or(stage),
        };
        match self.checkpoint_inner(py,CheckpointInput::Input{errors,local_failure,abort,phase},members)? {
            CheckpointOutput::Input(rows)=>Ok(rows),
            _=>unreachable!("typed original input checkpoint output"),
        }
    }
    pub(crate) fn publication_agreement_owned(
        &self,
        py: Python<'_>,
        states: &[Arc<PreparedRequestState>],
        errors: Vec<String>,
    ) -> PyResult<Vec<Vec<String>>> {
        self.owner.check()?;
        let (members,failure)=self.numerical_members(states);
        match self.checkpoint_inner(
            py,
            CheckpointInput::Publication {
                errors,
                local_failure: failure,
            },
            members,
        )? {
            CheckpointOutput::Publication(outcomes) => Ok(outcomes),
            _ => unreachable!("typed original publication checkpoint output"),
        }
    }
    /// Close only the original failed rows after validating the entire numerical
    /// cohort. Existing compute scopes and the same terminal receipt remain live.
    pub(crate) fn close_failed_input_rows_owned(&self, states: &[Arc<PreparedRequestState>]) -> PyResult<()> {
        self.owner.check()?;
        let ids = {
            let original = self.owner.state.lock().unwrap();
            states.iter().map(|state| original.entries.iter().find_map(|(id, entry)|
                entry.request_state.as_ref().filter(|same| Arc::ptr_eq(same, state)).map(|_| *id))
                .ok_or_else(|| PyRuntimeError::new_err("failed input outcome lost its original Entry")))
                .collect::<PyResult<Vec<_>>>()?
        };
        let mut errors=Vec::new();
        for id in ids {
            if let Err(error)=self.start_terminal(id, false) { errors.push(error); }
        }
        crate::sequence_cleanup::grouped("failed input rows could not all start their original terminal", errors)
    }
    pub(crate) fn input_outcome_projection_unknown_owned(&self, states: &[Arc<PreparedRequestState>], message: &str) {
        let ids = {
            let original = self.owner.state.lock().unwrap();
            states.iter().filter_map(|state| original.entries.iter().find_map(|(id, entry)|
                entry.request_state.as_ref().filter(|same| Arc::ptr_eq(same, state)).map(|_| *id)))
                .collect::<Vec<_>>()
        };
        for id in ids { self.owner.unknown(id, format!("numerical input-outcome projection unconfirmed: {message}")); }
    }
    fn start_terminal(&self, id: u64, cancelled: bool) -> PyResult<()> {
        self.owner
            .terminal_owned(id, cancelled)
            .map(drop)
            .map_err(|failure| failure.into_python())
    }
    fn clear_closing(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let rows = {
            let state = self.owner.state.lock().unwrap();
            state
                .entries
                .iter()
                .filter_map(|(id, entry)| {
                    (entry.scheduler.is_some() && entry.phase == Phase::Closing)
                        .then(|| entry.request_state.clone().map(|value| (*id, value)))
                        .flatten()
                })
                .collect::<Vec<_>>()
        };
        let mut busy = Vec::new();
        for (id, request) in rows {
            match crate::forward_handoff::request_batch::clear_terminal_numerical_projection(
                py, &request,
            ) {
                Ok(()) => {}
                Err(DataFlowError::Busy(_)) => busy.push(id),
                Err(error) => {
                    self.owner.unknown(id, error.to_string());
                    return Err(crate::client::error(error));
                }
            }
        }
        Ok(busy)
    }
    fn project(&self, py: Python<'_>, id: u64, request: &Bound<'_, PyAny>) -> PyResult<()> {
        let state = {
            let original = self.owner.state.lock().unwrap();
            let entry = original
                .entries
                .get(&id)
                .ok_or_else(|| PyRuntimeError::new_err("original scheduler Entry retired"))?;
            if entry.phase != Phase::Active || entry.aborted || entry.unknown.is_some() {
                return Err(PyRuntimeError::new_err(
                    "original numerical request admission is closed",
                ));
            }
            entry
                .request_state
                .clone()
                .filter(|state| state.preparation_succeeded())
                .ok_or_else(|| {
                    PyRuntimeError::new_err("original request preparation did not succeed")
                })?
        };
        let prepared = NativePreparedRequest {
            state: state.clone(),
        };
        let ids = request
            .getattr("origin_input_ids")
            .or_else(|error| {
                if error.is_instance_of::<PyAttributeError>(py) { request.getattr("input_ids") }
                else { Err(error) }
            })?;
        let parameters = prepared.compute_parameters(py, &ids)?;
        let parameters = parameters.bind(py).downcast::<PyDict>()?;
        let stride = state
            .plan
            .metadata
            .get("native_state_checkpoint_stride")
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| {
                        PyRuntimeError::new_err("checkpoint stride must be a non-negative integer")
                    })
            })
            .transpose()?
            .unwrap_or(0);
        let extra = info(request)?.unwrap_or_else(|| PyDict::new(py));
        extra.set_item("omni_flow", parameters)?;
        request.setattr("input_extra_infos", extra)?;
        request.setattr("prefill_checkpoint_stride", stride)?;
        request.setattr("native_prepared_request", Py::new(py, prepared)?)?;
        Ok(())
    }
    fn deliver_observation(&self, id: u64, terminal: bool) {
        let observation = {
            let state = self.owner.state.lock().unwrap();
            state.entries.get(&id).and_then(|entry| {
                if terminal {
                    entry.observation.clone()
                } else {
                    entry.native_ready_observation.clone()
                }
            })
        };
        if let Some(observation) = observation {
            observation.observed();
        }
    }
    fn await_freshly_admitted_preparation(&self, py: Python<'_>) -> PyResult<()> {
        let fresh_ids = {
            let mut pending = self.freshly_admitted.lock().unwrap();
            if pending.is_empty() {
                return Ok(());
            }
            std::mem::take(&mut *pending)
        };
        if self.intake_ready_wait.is_zero() {
            return Ok(());
        }
        let owner = self.owner.clone();
        let _ = self.owner.progress.wait_until_progress_or_timeout(
            py,
            self.intake_ready_wait,
            move || {
                let state = owner.state.lock().unwrap();
                fresh_ids.iter().all(|id| {
                    state.entries.get(id).is_none_or(|entry| {
                        entry.phase != Phase::Preparing
                            || entry.aborted
                            || entry.unknown.is_some()
                    })
                })
            },
        )?;
        Ok(())
    }
    fn await_freshly_closing_terminal(&self, py: Python<'_>, busy_ids: &[u64]) -> PyResult<()> {
        let fresh_ids = {
            let mut pending = self.freshly_closing.lock().unwrap();
            if pending.is_empty() {
                return Ok(());
            }
            let mut cleared = Vec::with_capacity(pending.len());
            let mut remaining = Vec::new();
            for id in pending.drain(..) {
                if busy_ids.contains(&id) {
                    remaining.push(id);
                } else {
                    cleared.push(id);
                }
            }
            *pending = remaining;
            cleared
        };
        if fresh_ids.is_empty() || self.intake_ready_wait.is_zero() {
            return Ok(());
        }
        let owner = self.owner.clone();
        let _ = self.owner.progress.wait_until_progress_or_timeout(
            py,
            self.intake_ready_wait,
            move || {
                let state = owner.state.lock().unwrap();
                fresh_ids.iter().all(|id| {
                    state.entries.get(id).is_none_or(|entry| {
                        entry.phase != Phase::Closing || entry.unknown.is_some()
                    })
                })
            },
        )?;
        Ok(())
    }
}

#[pymethods]
impl NativeGenerationScheduler {
    #[new]
    #[pyo3(signature=(control,scheduler,rpc_bridge,participants,members,rank,collective=None,*,emits_output,generation_sender=None,numerical_slots=None,intake_ready_wait_ms=None,prefill_batch_max_wait_ms=None,prefill_batch_min_tokens=None,pipeline_stages=1))]
    fn new(
        py: Python<'_>,
        control: &NativeComputeControl,
        scheduler: &Bound<'_, PyAny>,
        rpc_bridge: &Bound<'_, PyAny>,
        participants: &Bound<'_, PyAny>,
        members: Vec<i64>,
        rank: usize,
        collective: Option<&Bound<'_, PyCapsule>>,
        emits_output: bool,
        generation_sender: Option<&Bound<'_, PyCapsule>>,
        numerical_slots: Option<Py<NativeNumericalSlotRelease>>,
        intake_ready_wait_ms: Option<u64>,
        prefill_batch_max_wait_ms: Option<u64>,
        prefill_batch_min_tokens: Option<usize>,
        pipeline_stages: usize,
    ) -> PyResult<Self> {
        control.owner.check()?;
        let identity = GroupIdentity { members, rank };
        identity
            .validate()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let size = control
            .owner
            .launch
            .get()
            .ok_or_else(|| PyRuntimeError::new_err("bind original generation launch first"))?
            .binding
            .tp_size as usize;
        if size != identity.members.len() {
            return Err(PyRuntimeError::new_err(
                "actual scheduler group differs from original generation topology",
            ));
        }
        let owner = control.owner.clone();
        let agreement = match collective {
            Some(capsule) => {
                let service = omni_native_runtime::bindings::service_abi::import_capsule(capsule)?;
                Agreement::Distributed(
                    py.without_gil(|| {
                        omni_native_runtime::task::block_on(
                            scheduler_admission::SchedulerAdmission::bind(
                                owner.clone(),
                                service,
                                identity.clone(),
                            ),
                        )
                    })
                    .map_err(crate::client::error)?,
                )
            }
            None if size == 1 && rank == 0 => Agreement::Singleton,
            None => {
                return Err(PyRuntimeError::new_err(
                    "TP>1 generation requires torch-collective original native CPU-group service",
                ))
            }
        };
        let cleanup_binding=optional_attr(py,rpc_bridge,"input_transport_cleanup")?;
        let transport_cleanup=if cleanup_binding.is_none() {
            Arc::new(transport_cleanup::TransportCleanup::bind(py,rank,false)?)
        }else{
            cleanup_binding.extract::<PyRef<'_,transport_cleanup::NativeTransportCleanup>>()?.inner.clone()
        };
        let physical_failure_types=Arc::new(crate::client::physical_failure_types(py)?);
        let generation_sender = generation_egress::Sender::bind(py,generation_sender,emits_output)?;
        let native_rpc = super::scheduler_rpc::Binding::capture(py, rpc_bridge, scheduler, &owner.progress)?;
        let scheduler = weak(py, scheduler)?;
        let rpc_bridge = weak(py, rpc_bridge)?;
        let participants = crate::value::capture(participants)?;
        let intake_ready_wait = if pipeline_stages > 1 && intake_ready_wait_ms.is_none() {
            std::time::Duration::from_secs(30)
        } else {
            configured_intake_ready_wait(intake_ready_wait_ms)?
        };
        let prefill_batch_max_wait = if pipeline_stages > 1 {
            std::time::Duration::ZERO
        } else {
            configured_prefill_batch_max_wait(prefill_batch_max_wait_ms)?
        };
        let prefill_batch_min_tokens = configured_prefill_batch_min_tokens(prefill_batch_min_tokens)?;
        {
            let mut original = owner.state.lock().unwrap();
            if original.scheduler_bound || !original.entries.is_empty() || !original.accepting {
                return Err(PyRuntimeError::new_err(
                    "bind exactly one generation scheduler before original owner admission",
                ));
            }
            original.scheduler_bound = true;
        }
        Ok(Self {
            owner,
            scheduler,
            rpc_bridge,
            native_rpc,
            generation_sender,
            transport_cleanup,
            numerical_slots,
            physical_failure_types,
            participants,
            agreement: Mutex::new(Some(agreement)),
            sequence: AtomicU64::new(0),
            next_order: AtomicU64::new(0),
            group_rank: rank,
            freshly_admitted: Mutex::new(Vec::new()),
            freshly_closing: Mutex::new(Vec::new()),
            intake_ready_wait,
            prefill_batch_max_wait,
            prefill_batch_min_tokens,
            prefill_batch_deadline: Mutex::new(None),
        })
    }
    /// Startup-only attachment for integrations that construct their numerical
    /// pool after the bridge. It cannot replace a live or existing binding.
    fn bind_numerical_slots(&mut self, slots: Py<NativeNumericalSlotRelease>) -> PyResult<()> {
        self.owner.check()?;
        let original = self.owner.state.lock().unwrap();
        if self.numerical_slots.is_some() || !original.entries.is_empty() || !original.accepting {
            return Err(PyRuntimeError::new_err("bind numerical slots once before generation admission"));
        }
        self.numerical_slots=Some(slots);
        Ok(())
    }
    fn input_transport_cleanup(&self,request:Py<PyAny>)->transport_cleanup::NativeTransportCleanupScope {
        transport_cleanup::NativeTransportCleanupScope::new(self.transport_cleanup.clone(),request)
    }
    #[getter]
    fn version(&self) -> u32 {
        1
    }
    #[getter]
    fn rpc(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.rpc_bridge(py)?.getattr("rpc")?.unbind())
    }
    #[getter]
    fn pending(&self, py: Python<'_>) -> PyResult<bool> {
        self.owner.check()?;
        let resources = self
            .owner
            .state
            .lock()
            .unwrap()
            .entries
            .values()
            .any(|entry| entry.scheduler.is_some());
        Ok(resources || self.native_rpc.pending(py)?)
    }
    fn __bool__(&self) -> PyResult<bool> {
        self.owner.check()?;
        Ok(self
            .owner
            .state
            .lock()
            .unwrap()
            .entries
            .values()
            .any(|entry| entry.scheduler.is_some()))
    }
    #[getter]
    fn _shutdown_started(&self, _py: Python<'_>) -> PyResult<bool> {
        self.owner.check()?;
        Ok(!self.owner.state.lock().unwrap().accepting || self.native_rpc.shutdown_started())
    }
    fn serving_participants(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::value::project(py, &self.participants).map(Bound::unbind)
    }
    /// A consecutive, numerically validated segment of the original SG
    /// receive batch. Controls flush the segment before their original action.
    /// This Vec is transient DTO data, never another pending/capacity authority.
    fn admit_batch(&self, py: Python<'_>, requests: &Bound<'_, PyAny>) -> PyResult<()> {
        self.owner.check()?;
        let mut rows = Vec::new();
        let mut members = Vec::new();
        let mut errors = Vec::new();
        for (index, request) in requests.try_iter()?.enumerate() {
            let request = request?;
            let rid = request.getattr("rid")?.extract::<String>()?;
            omni_flow_llm_engine::generate::GenerateTrace::request_event("bridge.capture_begin",&rid,None,None);
            let (metadata, group) = match metadata(&request) {
                Ok(value) => {errors.push(None);value},
                Err(error) => {
                    errors.push(Some(scheduler_admission::intake_rows::Rejection::invalid(format!("{rid}: invalid generation metadata: {error}"))));
                    (Map::new(), None)
                }
            };
            omni_flow_llm_engine::generate::GenerateTrace::request_event("bridge.capture_end",&rid,None,metadata.get("prefill_len").and_then(Value::as_u64).and_then(|n|usize::try_from(n).ok()));
            let local = u64::try_from(index)
                .map_err(|_| PyRuntimeError::new_err("generation intake size overflow"))?;
            members.push(Member {
                id: local,
                identity: Identity {
                    rid: rid.clone(),
                    group: group.clone(),
                },
            });
            rows.push((request.unbind(), rid, metadata, group));
        }
        let available={
            let original=self.owner.state.lock().unwrap();
            for (error,preflight) in errors.iter_mut().zip(intake_row_errors(&original,&members)) {
                if preflight.is_some(){*error=preflight;}
            }
            intake_available(&original,self.owner.capacity,self.next_order.load(Ordering::Acquire))
        };
        let outcomes=match self.checkpoint_inner(py,CheckpointInput::IntakeRows{errors,available},members.clone())? {
            CheckpointOutput::IntakeRows(outcomes)=>outcomes,
            _=>unreachable!("typed original intake row checkpoint"),
        };
        if outcomes.iter().any(Option::is_some) {
            // Capture every rejected route before submitting any frame. Healthy
            // rows stay as transient DTOs until the actual rejection ACK fence.
            let aborts=rows.iter().zip(&outcomes).map(|((request,rid,_,_),outcome)| {
                outcome.as_ref().map(|error|Ok(generation_egress::Abort::rejected(
                    rid,optional_attr(py,request.bind(py),"http_worker_ipc")?.extract()?,error.status,error.message.clone(),
                ))).transpose()
            }).collect::<PyResult<Vec<_>>>()?;
            let mut receipts=vec![];
            let mut errors=vec![];
            for ((request,_,_,_),abort) in rows.iter().zip(aborts) {
                let Some(abort)=abort else{continue;};
                // No Entry/claim exists for this rejected intake. The local
                // transaction retains every actual send receipt to completion.
                let cleanup=(|| -> PyResult<()> {
                    self.transport_cleanup.cleanup(py,request.bind(py))?;
                    Ok(())
                })();
                if let Err(error)=cleanup {errors.push(format!("intake tensor IPC cleanup: {error}"));continue;}
                match self.generation_sender.submit(abort) {
                    Ok(Some(receipt))=>receipts.push(receipt),Ok(None)=>{},
                    Err(error)=>errors.push(format!("intake failure reply: {error}")),
                }
            }
            match self.join_intake_deliveries(py,receipts) {
                Ok(failures)=>errors.extend(failures),Err(error)=>errors.push(error.to_string()),
            }
            let confirmed=match self.checkpoint_inner(py,CheckpointInput::Intake{errors},members.clone()) {
                Ok(CheckpointOutput::Publication(outcomes))=>outcomes,
                Ok(_)=>unreachable!("typed intake delivery checkpoint"),
                Err(error)=>{self.owner.state.lock().unwrap().accepting=false;return Err(error);},
            };
            if confirmed.iter().any(|errors|!errors.is_empty()) {
                self.owner.state.lock().unwrap().accepting=false;
                return Err(omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(format!("original intake failure delivery unconfirmed: {confirmed:?}")));
            }
        }
        // Startup bound this as the only admission channel. During this
        // synchronous intake no other scheduler admits; completed native work
        // can only free original capacity. No request IO is awaited here.
        let mut admitted_ids = Vec::new();
        for ((request, rid, metadata, group),outcome) in rows.into_iter().zip(outcomes) {
            if outcome.is_some(){continue;}
            let prefill_tokens = request_prefill_tokens(request.bind(py), &metadata);
            let order = self
                .next_order
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                    value.checked_add(1)
                })
                .map_err(|_| PyRuntimeError::new_err("scheduler projection order exhausted"))?;
            let owner = self.owner.clone();
            let admission = py
                .without_gil(|| {
                    owner.admit_scheduler_owned(
                        native_request::OwnedRequestIdentity { rid, group },
                        metadata,
                    )
                })
                .map_err(|failure| failure.into_python())?;
            let projection = RequestProjection {
                transport: request,
                numerical: None,
                order,
                prefill_tokens,
                admitted: false,
                terminal_delivered: false,
                rejection: None,
                first_logged: false,
                delivery: false,
                failure_delivery: None,
                binding: None,
                binding_done: false,
            };
            let mut original = self.owner.state.lock().unwrap();
            let entry = original
                .entries
                .get_mut(&admission.id)
                .ok_or_else(|| PyRuntimeError::new_err("accepted original scheduler Entry lost"))?;
            if entry.scheduler.is_some() {
                return Err(PyRuntimeError::new_err(
                    "original scheduler projection already mounted",
                ));
            }
            entry.scheduler = Some(projection);
            admitted_ids.push(admission.id);
        }
        if !admitted_ids.is_empty() {
            self.freshly_admitted.lock().unwrap().extend(admitted_ids);
        }
        Ok(())
    }
    fn admit(&self, py: Python<'_>, request: &Bound<'_, PyAny>) -> PyResult<bool> {
        // Direct SG single-request entry is itself one original receive
        // segment; the normal receive loop calls admit_batch for the full run.
        self.admit_batch(py, PyList::new(py, [request])?.as_any())?;
        Ok(false)
    }
    fn borrow(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
        transport: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let id = self.locate(transport)?;
        // Req is a new numerical object. Reuse the exact already-bound
        // native projection and business values, never a tensor/resource dict.
        let prepared = transport.getattr("native_prepared_request")?;
        let original = prepared.extract::<PyRef<'_, NativePreparedRequest>>()?;
        let matches = {
            let owner = self.owner.state.lock().unwrap();
            owner
                .entries
                .get(&id)
                .and_then(|entry| entry.request_state.as_ref())
                .is_some_and(|state| Arc::ptr_eq(state, &original.state))
        };
        if !matches {
            return Err(PyRuntimeError::new_err(
                "numerical projection differs from original Entry",
            ));
        }
        let extra = info(request)?.unwrap_or_else(|| PyDict::new(py));
        let source = info(transport)?
            .ok_or_else(|| PyRuntimeError::new_err("prepared numerical metadata missing"))?;
        extra.set_item(
            "omni_flow",
            source
                .get_item("omni_flow")?
                .ok_or_else(|| PyRuntimeError::new_err("prepared numerical metadata missing"))?,
        )?;
        request.setattr("input_extra_infos", extra)?;
        request.setattr("native_prepared_request", &prepared)?;
        request.setattr(
            "prefill_checkpoint_stride",
            transport.getattr("prefill_checkpoint_stride")?,
        )?;
        let replacement = request.clone().unbind();
        let old = {
            let mut state = self.owner.state.lock().unwrap();
            let row = state
                .entries
                .get_mut(&id)
                .and_then(|entry| entry.scheduler.as_mut())
                .ok_or_else(|| PyRuntimeError::new_err("scheduler projection retired"))?;
            row.numerical.replace(replacement)
        };
        drop(old);
        Ok(())
    }
    fn reject(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
        output: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.owner.check()?;
        match self.locate(request) {
            Ok(id) => {
                let output = output.clone().unbind();
                let old = {
                    let mut state = self.owner.state.lock().unwrap();
                    state
                        .entries
                        .get_mut(&id)
                        .and_then(|entry| entry.scheduler.as_mut())
                        .unwrap()
                        .rejection
                        .replace(output)
                };
                drop(old);
                self.start_terminal(id, true)
            }
            Err(_) => {
                let rid:String=request.getattr("rid")?.extract()?;
                let abort=generation_egress::Abort::capture(output,&rid)?;
                let result=(|| -> PyResult<()> {
                    let receipt=self.generation_sender.submit(abort)?.into_iter().collect();
                    let failures=self.join_intake_deliveries(py,receipt)?;
                    if failures.is_empty() {Ok(())} else {
                        Err(omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(format!("original pre-admission failure reply unconfirmed: {failures:?}")))
                    }
                })();
                if result.is_err() {self.owner.state.lock().unwrap().accepting=false;}
                result
            }
        }
    }
    fn abort(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
        groups: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.owner.check()?;
        let prefix = request.getattr("rid")?.extract::<String>()?;
        let all = request.getattr("abort_all")?.extract::<bool>()?;
        let existing = groups.extract::<std::collections::HashSet<(String, String)>>()?;
        let targets = {
            let state = self.owner.state.lock().unwrap();
            let selected_groups = state
                .entries
                .values()
                .filter(|entry| {
                    entry.scheduler.is_some() && (all || entry.rid.starts_with(&prefix))
                })
                .filter_map(|entry| entry.group.clone())
                .chain(existing)
                .collect::<std::collections::HashSet<_>>();
            state
                .entries
                .iter()
                .filter(|(_, entry)| {
                    entry.scheduler.is_some()
                        && (all
                            || entry.rid.starts_with(&prefix)
                            || entry
                                .group
                                .as_ref()
                                .is_some_and(|group| selected_groups.contains(group)))
                })
                .map(|(id, entry)| (*id, entry.group.clone()))
                .collect::<Vec<_>>()
        };
        for (id, group) in targets {
            if let Some(group) = group {
                groups.call_method1("add", (group,))?;
            }
            self.start_terminal(id, true)?;
        }
        self.clear_closing(py).map(|_| ())
    }
    fn ready_outputs(&self, py: Python<'_>, requests: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let ready = PyList::empty(py);
        for request in requests.try_iter()? {
            let request = request?;
            let id = self.locate(&request)?;
            let finished = request.call_method0("finished")?.is_truthy()?;
            let delivered = {
                let state = self.owner.state.lock().unwrap();
                state
                    .entries
                    .get(&id)
                    .and_then(|entry| entry.scheduler.as_ref())
                    .is_some_and(|row| row.terminal_delivered)
            };
            if finished && !delivered {
                let original = {
                    let owner = self.owner.state.lock().unwrap();
                    owner.entries.get(&id).and_then(|entry| entry.request_state.clone())
                };
                // Attribute access may run a numerical DTO descriptor. Its
                // exceptions (including nested Unknown/cancellation) are not
                // pure schema refusals and cannot authorize a settled result.
                let selection = (|| -> PyResult<NativeResult<()>> {
                    if let Some(original) = original.as_ref().filter(|state| state.compute_started()) {
                        if !original.generation_unsuccessful_owned().map_err(crate::client::error)? {
                            let end = match terminal_checkpoint_coordinate(py, &request, original)? {
                                Ok(end) => end,
                                Err(error) => return Ok(Err(error)),
                            };
                            if let Err(error) = crate::forward_handoff::request_batch::request_terminal_checkpoint_owned(
                                original, end) { return Ok(Err(error)); }
                        }
                    }
                    request.setattr("finished_output", false)?;
                    Ok(Ok(()))
                })();
                match selection {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        // This error was constructed by the exact primitive
                        // DTO checks below, before any terminal resource IO.
                        let original = original.as_ref().ok_or_else(|| PyRuntimeError::new_err(
                            "terminal coordinate has no original request state"))?;
                        if let Err(record) = original.record_numerical_failure(&error.to_string()) {
                            self.owner.unknown(id, record.to_string());
                            self.start_terminal(id, false)?;
                            return Err(crate::client::error(record));
                        }
                    }
                    Err(error) => {
                        self.owner.unknown(id, format!("terminal numerical DTO observation unconfirmed: {error}"));
                        self.start_terminal(id, false)?;
                        self.clear_closing(py)?;
                        let unknown = omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                            "terminal numerical DTO observation is unconfirmed");
                        unknown.set_cause(py, Some(error));
                        return Err(unknown);
                    }
                }
                // Even a pure coordinate refusal must close admission and
                // join the original terminal; the caller need not abort it.
                self.start_terminal(id, false)?;
                self.freshly_closing.lock().unwrap().push(id);
            } else {
                ready.append(request)?;
            }
        }
        self.clear_closing(py)?;
        Ok(ready.into_any().unbind())
    }
    fn publish_outputs(&self, py: Python<'_>, requests: &Bound<'_, PyAny>) -> PyResult<()> {
        self.owner.check()?;
        let mut original = Vec::new();
        let result = (|| -> PyResult<()> {
            // Validate the complete engine cohort before consuming even one
            // incremental resource row. Python objects here are only ordinary
            // SGLang numerical DTOs, never resource ownership or callbacks.
            for request in requests.try_iter()? {
                let request = request?;
                let id = self.locate(&request)?;
                let state = {
                    let owner = self.owner.state.lock().unwrap();
                    owner
                        .entries
                        .get(&id)
                        .and_then(|entry| entry.request_state.clone())
                }
                .ok_or_else(|| PyRuntimeError::new_err("original output request state missing"))?;
                if original.iter().any(|(seen, _, _)| *seen == id) {
                    return Err(PyRuntimeError::new_err("duplicate original output request"));
                }
                original.push((id, state, request.unbind()));
            }
            let mut staged = Vec::with_capacity(original.len());
            for (_, state, request) in &original {
                let output =
                    crate::forward_handoff::request_batch::preview_scheduler_output_owned(state)
                        .map_err(crate::client::error)?;
                if output
                    .resource_metadata
                    .as_object()
                    .is_some_and(|resource| {
                        output
                            .sample_metadata
                            .keys()
                            .any(|key| resource.contains_key(key))
                    })
                {
                    return Err(PyRuntimeError::new_err(
                        "sample business metadata collides with native resource fields",
                    ));
                }
                if omni_flow_llm_engine::generate::GenerateTrace::output_diagnostics_enabled() {
                    omni_flow_llm_engine::generate::GenerateTrace::output_event("scheduler_resource_metadata",serde_json::json!({
                        "native_output":optional_attr(py,request.bind(py),"native_output_metadata")?.extract::<bool>().unwrap_or(false),
                        "keys":output.resource_metadata.as_object().map(|m|m.keys().collect::<Vec<_>>()),
                        "proof_count":output.resource_metadata.get("native_complete_proofs").and_then(Value::as_array).map(Vec::len)}));
                }
                let resource = crate::value::project(py, &output.resource_metadata)?;
                let mut sample_metadata=output.sample_metadata.clone();
                let mut custom=output.customized_metadata.clone();
                let mut hidden=None;let mut routed=None;
                let finished=optional_attr(py,request.bind(py),"finished_len")?;
                let visible=if finished.is_none() {None}else {
                    let generated=finished.extract::<usize>()?;
                    Some(state.plan.prefill_len.checked_sub(state.plan.prefix_len)
                        .and_then(|prompt|prompt.checked_add(generated.saturating_sub(1)))
                        .ok_or_else(||PyRuntimeError::new_err("numerical hidden-state visible range overflow"))?)
                };
                for (field,destination) in &output.output_destinations {
                    let Some(packets)=sample_metadata.remove(field) else {continue;};
                    let Value::Array(packets)=packets else {return Err(PyRuntimeError::new_err("native numerical output notifications must be an array"));};
                    match destination {
                        crate::forward_handoff::request_batch::NumericalOutputDestination::HiddenStates=>{
                            if hidden.is_some() {return Err(PyRuntimeError::new_err("multiple numerical sources target hidden_states"));}
                            hidden=Some(Value::Array(clip_hidden_packets(packets,visible)?));
                        }
                        crate::forward_handoff::request_batch::NumericalOutputDestination::RoutedExperts{start}=>{
                            // Preserve the original noncumulative, single-packet
                            // terminal wire contract. Per-forward receipts stay
                            // on the original typed output ledger meanwhile.
                            if request.bind(py).call_method0("finished")?.is_truthy()? {
                                if routed.is_some() {return Err(PyRuntimeError::new_err("multiple token sources target routed_experts"));}
                                let limit=if finished.is_none(){None}else{
                                    Some(state.plan.prefill_len.checked_add(finished.extract::<usize>()?.saturating_sub(1))
                                        .ok_or_else(||PyRuntimeError::new_err("token output visible range overflow"))?.saturating_sub(*start))
                                };
                                routed=single_token_packet(packets,limit)?;
                            }
                        }
                        crate::forward_handoff::request_batch::NumericalOutputDestination::CustomizedInfo=>{
                            if custom.insert(field.clone(),Value::Array(packets)).is_some() {return Err(PyRuntimeError::new_err("customized metadata replaces a declared Tensor output"));}
                        }
                    }
                }
                let sample=crate::value::project(py,&Value::Object(sample_metadata))?;
                let custom=crate::value::project(py,&Value::Object(custom))?;
                let old_custom=optional_attr(py,request.bind(py),"customized_info")?;
                let customized=if old_custom.is_none() {PyDict::new(py)}else {old_custom.downcast::<PyDict>()?.copy()?};
                customized.update(custom.downcast::<PyDict>()?.as_mapping())?;
                let hidden=hidden.map(|value|crate::value::project(py,&value).map(|value|value.unbind())).transpose()?;
                if hidden.is_some() {
                    let old_hidden=optional_attr(py,request.bind(py),"hidden_states")?;
                    if !old_hidden.is_none() {old_hidden.downcast::<PyList>()?;}
                }
                let old = optional_attr(py, request.bind(py), "output_extra_info")?;
                let extra = replace_ledger_resource_output(py, &old, resource.downcast::<PyDict>()?)?;
                let routed=routed.map(|value|crate::value::project(py,&value).map(|value|value.unbind())).transpose()?;
                staged.push((output, extra, sample,customized,hidden,routed));
            }
            // No IO or scheduler reentry occurs between the frozen snapshots
            // and their checked consume. A stale concurrent publication fails
            // closed on the same Owner rather than exporting mismatched rows.
            for ((_, state, _), (output, _, _, _, _, _)) in original.iter().zip(&staged) {
                crate::forward_handoff::request_batch::consume_scheduler_output_owned(
                    state, output,
                )
                .map_err(crate::client::error)?;
            }
            for ((_, _, request), (_, extra, sample,customized,hidden,routed)) in original.iter().zip(staged) {
                request.bind(py).setattr("output_extra_info", extra)?;
                request
                    .bind(py)
                    .setattr("request_customized_info", sample)?;
                request.bind(py).setattr("customized_info",customized)?;
                if let Some(hidden)=hidden {request.bind(py).setattr("hidden_states",hidden)?;}
                if let Some(routed)=routed {request.bind(py).setattr("routed_experts",routed)?;}
            }
            Ok(())
        })();
        if let Err(error) = &result {
            for (id, _, _) in &original {
                self.owner.unknown(
                    *id,
                    format!("native output projection unconfirmed: {error}"),
                );
            }
        }
        result
    }
    fn poll(&self, py: Python<'_>) -> PyResult<()> {
        self.owner.check()?;
        // Separate RPC migration remainder, not generation resource handling.
        self.native_rpc.poll(py)?;
        self.clear_closing(py)?;
        let members = self.cohort();
        if members.is_empty() {
            self.freshly_admitted.lock().unwrap().clear();
            self.freshly_closing.lock().unwrap().clear();
            *self.prefill_batch_deadline.lock().unwrap() = None;
            return Ok(());
        }
        let unadmitted = self.unadmitted_cohort();
        if unadmitted.is_empty() {
            self.freshly_admitted.lock().unwrap().clear();
            *self.prefill_batch_deadline.lock().unwrap() = None;
        } else {
        self.await_freshly_admitted_preparation(py)?;
        let prepared = self.checkpoint(py, Stage::Preparation, unadmitted.clone())?;
        for decision in prepared {
            if !matches!(
                decision.ranks.get(self.group_rank),
                Some(Observation::Pending)
            ) {
                self.deliver_observation(decision.id, false);
            }
            let transport = {
                let state = self.owner.state.lock().unwrap();
                state
                    .entries
                    .get(&decision.id)
                    .and_then(|entry| entry.scheduler.as_ref())
                    .filter(|row| !row.admitted)
                    .map(|row| row.transport.clone_ref(py))
            };
            let Some(transport) = transport else {
                continue;
            };
            let binding_done = {
                let state = self.owner.state.lock().unwrap();
                state
                    .entries
                    .get(&decision.id)
                    .and_then(|entry| entry.scheduler.as_ref())
                    .is_some_and(|row| row.binding_done)
            };
            if binding_done {
                continue;
            }
            let failure = if decision.prepared() {
                request_boundary(&self.owner,decision.id,"bridge.observed_ready");
                let projected=self.project(py, decision.id, transport.bind(py));
                request_boundary(&self.owner,decision.id,"bridge.project_end");
                match projected {
                    Ok(()) => None,
                    Err(error) => {
                        Some(omni_flow_llm_engine::generation_protocol::Failure::Native {
                            kind: omni_flow_llm_engine::generation_protocol::ErrorKind::Invalid,
                            message: format!("native numerical binding failed: {error}"),
                        })
                    }
                }
            } else if !decision
                .ranks
                .iter()
                .any(|row| matches!(row, Observation::Pending))
            {
                Some(omni_flow_llm_engine::generation_protocol::Failure::Group {
                    context: "TP native preparation failed".into(),
                    failures: decision
                        .ranks
                        .iter()
                        .filter_map(|row| match row {
                            Observation::PreparationFailed { failure } => Some(failure.clone()),
                            _ => None,
                        })
                        .collect(),
                })
            } else {
                continue;
            };
            let mut state = self.owner.state.lock().unwrap();
            let entry = state.entries.get_mut(&decision.id).unwrap();
            if let Some(failure) = &failure {
                entry.native_primary.push(
                    DataFlowError::Invalid(format!(
                        "native scheduler bind/preparation failed: {failure:?}"
                    ))
                    .into(),
                );
            }
            let row = entry.scheduler.as_mut().unwrap();
            row.binding = failure;
            row.binding_done = true;
        }
        // No rank resumes a numerical request before all original ranks have
        // finished the required binding. Partial local projection remains on
        // the same Entry and joins terminal on any peer failure.
        let leader_prefill_release = if self.group_rank == 0 {
            Some(self.evaluate_leader_prefill_batch_release(&unadmitted))
        } else {
            None
        };
        let bound = self.checkpoint_with_prefill_release(
            py,
            Stage::Binding,
            unadmitted,
            leader_prefill_release,
        )?;
        let agreed_prefill_release = bound
            .first()
            .and_then(|decision| decision.prefill_batch_release)
            .unwrap_or(true);
        let mut ready_to_resume = Vec::new();
        for decision in bound {
            let candidate = {
                let state = self.owner.state.lock().unwrap();
                state
                    .entries
                    .get(&decision.id)
                    .and_then(|entry| entry.scheduler.as_ref())
                    .filter(|row| !row.admitted)
                    .map(|row| row.transport.clone_ref(py))
            };
            let Some(transport) = candidate else {
                continue;
            };
            let success = decision
                .ranks
                .iter()
                .all(|row| matches!(row, Observation::Bound));
            if decision
                .ranks
                .iter()
                .any(|row| matches!(row, Observation::Pending))
            {
                continue;
            }
            ready_to_resume.push((decision.id, transport, success, decision.ranks));
        }
        let should_release_prefill_batch = ready_to_resume.is_empty()
            || ready_to_resume.iter().any(|(_, _, success, _)| !*success)
            || agreed_prefill_release;
        if should_release_prefill_batch {
        for (decision_id, transport, success, ranks) in ready_to_resume {
            {
                let mut state = self.owner.state.lock().unwrap();
                state
                    .entries
                    .get_mut(&decision_id)
                    .and_then(|entry| entry.scheduler.as_mut())
                    .unwrap()
                    .admitted = true;
            }
            let submitted = (|| -> PyResult<()> {
                if success {
                    request_boundary(&self.owner,decision_id,"bridge.resume_begin");
                    self.scheduler(py)?
                        .call_method1("resume_generate_request", (transport,))?;
                    request_boundary(&self.owner,decision_id,"bridge.resume_end");
                } else {
                    let message =
                        format!("native request preparation rejected: {:?}", ranks);
                    self.scheduler(py)?
                        .call_method1("_reject_prepared_request", (transport, message, 503))?;
                }
                Ok(())
            })();
            if let Err(error) = submitted {
                // The SG numerical/scheduling boundary may have partially
                // constructed a Req. Do not return before peers reach their
                // same terminal checkpoint; physical ownership stays original.
                self.owner.unknown(
                    decision_id,
                    format!("SGLang numerical admission unconfirmed: {error}"),
                );
            }
        }
        }
        }
        let busy_closing = self.clear_closing(py)?;
        self.await_freshly_closing_terminal(py, &busy_closing)?;
        let terminal = self.checkpoint(py, Stage::Terminal, members)?;
        let mut delivering = Vec::new();
        for decision in terminal {
            if matches!(
                decision.ranks.get(self.group_rank),
                Some(Observation::Terminal { .. })
            ) {
                self.deliver_observation(decision.id, true);
            }
            if !decision.terminal_drained() {
                continue;
            }
            // All ranks select the same terminal cohort before any local
            // recheck/projection. A stale local owner must still join Delivery
            // with its failure, rather than strand peers after their output.
            delivering.push(Member {
                id: decision.id,
                identity: decision.identity.clone(),
            });
            let delivery_result = {
                let mut original = self.owner.state.lock().unwrap();
                original.entries.get_mut(&decision.id)
                    .and_then(|entry| entry.scheduler.as_mut())
                    .and_then(|row| row.failure_delivery.as_mut().and_then(generation_egress::Delivery::observe)
                        .map(|result| { if result.is_ok() { row.delivery=true; } result }))
            };
            if let Some(Err(error))=delivery_result {
                self.owner.unknown(decision.id,format!("generation failure reply acceptance unconfirmed: {error}"));
            }
            let selected = (|| -> PyResult<Option<(Py<PyAny>, Py<PyAny>, Option<Py<PyAny>>)>> {
                let mut original = self.owner.state.lock().unwrap();
                let entry = original.entries.get_mut(&decision.id).ok_or_else(|| {
                    PyRuntimeError::new_err("original terminal scheduler Entry retired")
                })?;
                if entry.phase != Phase::Terminal || !entry.physical_ok || entry.unknown.is_some() {
                    return Err(PyRuntimeError::new_err(
                        "scheduler terminal observation is no longer confirmed",
                    ));
                }
                entry.terminal_observed = true;
                let row = entry.scheduler.as_mut().ok_or_else(|| {
                    PyRuntimeError::new_err("original scheduler projection missing")
                })?;
                if row.terminal_delivered {
                    return Ok(None);
                }
                row.terminal_delivered = true;
                Ok(Some((
                    row.numerical
                        .as_ref()
                        .unwrap_or(&row.transport)
                        .clone_ref(py),
                    // Numerical Req has multimodal_inputs, while the original
                    // Tokenized DTO owns mm_inputs for THIS transport turn.
                    // Never ask the transport cleanup hook to infer a Req's
                    // schema or release a session's borrowed historical media.
                    row.transport.clone_ref(py),
                    row.rejection.as_ref().map(|value| value.clone_ref(py)),
                )))
            })();
            let (request, transport, rejection) = match selected {
                Ok(Some(row)) => row,
                Ok(None) => continue,
                Err(error) => {
                    self.owner.unknown(
                        decision.id,
                        format!("original terminal selection unconfirmed: {error}"),
                    );
                    continue;
                }
            };
            let delivered = (|| -> PyResult<bool> {
                let terminal_metadata =
                    decision.local_terminal_metadata.as_ref().ok_or_else(|| {
                        PyRuntimeError::new_err("completed original terminal metadata missing")
                    })?;
                let projected = crate::value::project(py, terminal_metadata)?;
                let old = optional_attr(py, request.bind(py), "output_extra_info")?;
                let extra = if old.is_none() {
                    PyDict::new(py)
                } else {
                    old.downcast::<PyDict>()?.copy()?
                };
                extra.update(projected.downcast::<PyDict>()?.as_mapping())?;
                request.bind(py).setattr("output_extra_info", extra)?;
                let failed = decision.ranks.iter().any(|rank| {
                    matches!(rank,Observation::Terminal {primary,cancelled,publication_errors}
                    if *cancelled || !primary.is_empty() || !publication_errors.is_empty())
                });
                let abort = match rejection {
                    Some(output) => Some(generation_egress::Abort::capture(output.bind(py), &decision.identity.rid)?),
                    None if failed => Some(generation_egress::Abort::failed(
                        &decision.identity.rid,
                        optional_attr(py,request.bind(py),"http_worker_ipc")?.extract()?,
                        decision.ranks.iter().any(|rank|matches!(rank,Observation::Terminal{cancelled:true,..})),
                        format!("native generation terminal failed: {:?}",decision.ranks),
                    )),
                    None=>None,
                };
                if let Some(abort)=abort {
                    // Original SG tensor IPC cleanup is not an MM fence. Its
                    // failure prevents submission; original Entry stays Unknown.
                    self.transport_cleanup.cleanup(py,transport.bind(py))?;
                    let receipt=self.generation_sender.start(abort,&self.owner.progress)?;
                    let mut original=self.owner.state.lock().unwrap();
                    let row=original.entries.get_mut(&decision.id).and_then(|e|e.scheduler.as_mut())
                        .ok_or_else(||PyRuntimeError::new_err("original terminal Entry lost before sender receipt installation"))?;
                    row.failure_delivery=receipt;
                    // A topology-proven non-emitter has no local frame to send.
                    row.delivery=row.failure_delivery.is_none();
                    drop(original);
                    // The failure frame is this request's sole terminal output.
                    // Overlap batches can still retain its numerical Req while
                    // the original sender receipt is pending or after retirement.
                    // Mirror the numerical streamer's emission marker without
                    // treating it as acceptance: Delivery still joins the real
                    // sender receipt and every rank before releasing the Entry.
                    request.bind(py).setattr("finished_output", true)?;
                    return Ok(false);
                } else {
                    let logprob = request.bind(py).getattr("return_logprob")?;
                    self.scheduler(py)?
                        .getattr("output_streamer")?
                        .call_method1(
                            "stream_output",
                            (PyList::new(py, [request.bind(py)])?, logprob),
                        )?;
                }
                Ok(true)
            })();
            match delivered {
                Ok(true) => {
                    let mut state = self.owner.state.lock().unwrap();
                    state
                        .entries
                        .get_mut(&decision.id)
                        .and_then(|entry| entry.scheduler.as_mut())
                        .unwrap()
                        .delivery = true;
                }
                Ok(false) => {},
                Err(error) => {
                    // This is the allowed SG numerical/transport error bridge.
                    // Preserve its diagnostic on the original Entry, then join
                    // the same collective; never strand a peer by early return.
                    self.owner.unknown(
                        decision.id,
                        format!("SGLang final output delivery unconfirmed: {error}"),
                    );
                }
            }
        }
        if !delivering.is_empty() {
            let delivered = self.checkpoint(py, Stage::Delivery, delivering)?;
            let mut recycled = Vec::new();
            let mut cleanup_error = None;
            for row in delivered {
                if !row
                    .ranks
                    .iter()
                    .all(|outcome| matches!(outcome, Observation::Delivered))
                {
                    if row.ranks.iter().all(|outcome| matches!(outcome,Observation::Delivered|Observation::Pending)) {
                        continue;
                    }
                    return Err(PyRuntimeError::new_err("all-rank terminal delivery is not confirmed; original Entries retained"));
                }
                // This is numerical slot recycling, after every original
                // physical Terminal and sender Accepted. Failure retains this
                // same Entry as Unknown; it cannot authorize retirement.
                let request = {
                    let original = self.owner.state.lock().unwrap();
                    original.entries.get(&row.id).and_then(|entry| entry.scheduler.as_ref())
                        // The wire DTO has no numerical row/KV slot. A request
                        // rejected before borrow installed an actual SG Req has
                        // nothing in the numerical allocator to recycle. Its
                        // transport cleanup and real all-rank delivery above
                        // are still mandatory; never synthesize Req.kv on DTOs.
                        .and_then(|projection| projection.numerical.as_ref())
                        .map(|request| request.clone_ref(py))
                };
                let cleanup = (|| -> PyResult<()> {
                    if let Some(request) = request {
                        if let Some(slots) = &self.numerical_slots {
                            slots.borrow(py).release(py, request.bind(py))?;
                        }
                        // None explicitly describes a compute integration with
                        // no SG numerical row allocator (for example a direct
                        // tensor layout). Production SG binds its actual pool
                        // unconditionally in the startup factory.

                    }
                    Ok(())
                })();
                if let Err(error) = cleanup {
                    self.owner.unknown(row.id, format!("terminal numerical slot recycle unconfirmed: {error}"));
                    cleanup_error.get_or_insert(error);
                }
                recycled.push(Member { id: row.id, identity: row.identity });
            }
            if !recycled.is_empty() {
                // A local numerical cleanup failure must reach the SAME
                // collective before any healthy peer retires its Entry.
                let confirmed = self.checkpoint(py, Stage::Delivery, recycled);
                let confirmed = match (confirmed, cleanup_error) {
                    (Ok(rows), None) => rows,
                    (Err(error), None) => return Err(error),
                    (_, Some(error)) => return Err(error),
                };
                for row in confirmed {
                    if !row.ranks.iter().all(|outcome| matches!(outcome, Observation::Delivered)) {
                        return Err(PyRuntimeError::new_err("all-rank numerical slot recycle is not confirmed; original Entries retained"));
                    }
                    self.owner.retire_scheduler_owned(row.id).map_err(crate::client::error)?;
                }
            }
        }
        Ok(())
    }
    fn wait_for_progress(&self, py: Python<'_>) -> PyResult<()> {
        self.owner.check()?;
        self.owner.progress.wait_existing_scheduler_progress(py, 1)
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.owner.check()?;
        {
            let mut state = self.owner.state.lock().unwrap();
            if !state.entries.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "original generation Entries must physically drain and retire before close",
                ));
            }
            state.accepting = false;
        }
        self.owner.release_projection_if_empty()?;
        self.native_rpc.close(py)?;
        Ok(())
    }
    fn rebind_drained_cache(&self, _cache: &Bound<'_, PyAny>) -> PyResult<()> {
        self.owner.check()?;
        if !self.owner.state.lock().unwrap().entries.is_empty() {
            return Err(PyRuntimeError::new_err(
                "original generation owner must drain before rebind",
            ));
        }
        Err(PyRuntimeError::new_err("original launch is immutable; use the native committed-launch replacement contract before rebind"))
    }
    fn submit_rpc(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
        callback: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.rpc_bridge(py)?
            .call_method1("submit_rpc", (request, callback))?;
        Ok(())
    }
    fn handle_embedding_lookup(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.owner.check()?;
        self.native_rpc.embedding(py,request.clone().unbind())?;
        Ok(py.None())
    }
    fn log_output(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
        _logger: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let id = self.locate(request)?;
        let emit = {
            let mut state = self.owner.state.lock().unwrap();
            let row = state
                .entries
                .get_mut(&id)
                .and_then(|entry| entry.scheduler.as_mut())
                .unwrap();
            let first = !row.first_logged;
            row.first_logged = true;
            first
        };
        if emit {
            let now = omni_flow_data_flow_v2::service::observability::monotonic_ns() as f64 / 1e9;
            let stats = request.getattr("time_stats")?;
            let queue = stats.getattr("wait_queue_entry_time")?.extract::<f64>()?;
            let line = format!(
                "[ttft.phase] rid={} queue_entry_mono={:.9} emit_mono={:.9} output_len={}\n",
                request.getattr("rid")?.extract::<String>()?,
                queue,
                now,
                request.getattr("output_ids")?.len()?
            );
            use std::io::Write;
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
        let _ = py;
        Ok(())
    }
}

/// Only these fields belong to ForwardLedger's resource response projection.
/// Other business fields and the original terminal-owned state checkpoint
/// projection remain on the Req. Presence here is protocol ownership, never a
/// prefix/name heuristic for model metadata or an MM completion declaration.
const LEDGER_RESOURCE_FIELDS: &[&str] = &[
    "native_complete_proofs", "native_output_rows",
    "native_prefill_end", "native_prefill_publications", "native_prefill_proofs",
    "native_sequence_producer", "native_sequence_slots", "native_sequence_start", "native_sequence_end",
    "native_private_producers", "native_retired_context_writers", "native_held_end",
    "native_context_published_slots",
];

fn replace_ledger_resource_output<'py>(
    py: Python<'py>, old: &Bound<'py, PyAny>, resource: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let extra = if old.is_none() { PyDict::new(py) } else { old.downcast::<PyDict>()?.copy()? };
    // The ledger snapshot describes current fields; its two incremental arrays
    // were consumed on the original owner. Absence cannot resurrect a previous
    // delta or an already removed tail from the numerical DTO's prior snapshot.
    for field in LEDGER_RESOURCE_FIELDS {
        if extra.contains(*field)? {extra.del_item(*field)?;}
    }
    extra.update(resource.as_mapping())?;
    Ok(extra)
}

#[cfg(test)]
mod resource_output_snapshot_tests {
    use super::*;

    #[test]
    fn next_resource_snapshot_never_replays_consumed_arrays_or_removed_tail() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let original = crate::value::project(py, &serde_json::json!({
                "business_tag":"keep", "native_state_checkpoint":{"end":64,"rank":0,"row":1}
            })).unwrap();
            let first_resource = crate::value::project(py, &serde_json::json!({
                "native_complete_proofs":[{"ticket":"child"}], "native_output_rows":[{"row":1}],
                "native_sequence_producer":"parent", "native_sequence_slots":[2],
                "native_sequence_start":64, "native_sequence_end":65
            })).unwrap();
            let first = replace_ledger_resource_output(py, &original, first_resource.downcast::<PyDict>().unwrap()).unwrap();
            assert!(first.contains("native_complete_proofs").unwrap());
            let next_resource = crate::value::project(py, &serde_json::json!({
                "native_private_producers":["parent"]
            })).unwrap();
            let next = replace_ledger_resource_output(py, first.as_any(), next_resource.downcast::<PyDict>().unwrap()).unwrap();
            let value = crate::value::capture(next.as_any()).unwrap();
            assert_eq!(value, serde_json::json!({
                "business_tag":"keep", "native_state_checkpoint":{"end":64,"rank":0,"row":1},
                "native_private_producers":["parent"]
            }));
            // Staging the new dictionary cannot mutate a previously frozen DTO.
            assert!(first.contains("native_complete_proofs").unwrap());
            let empty = PyDict::new(py);
            let cleared = replace_ledger_resource_output(py, next.as_any(), &empty).unwrap();
            assert!(!cleared.contains("native_private_producers").unwrap());
            assert_eq!(crate::value::capture(cleared.as_any()).unwrap(), crate::value::capture(&original).unwrap());
        });
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    transport_cleanup::register(module)?;
    module.add_class::<NativeNumericalSlotRelease>()?;
    module.add_class::<NativeGenerationScheduler>()
}

#[cfg(test)]
#[path="scheduler_binding_tests.rs"]
mod tests;

/// Clip only the response projection after EOS. Grant completion and the
/// original group ready/sent ledger still cover every physically copied row.
fn clip_hidden_packets(packets:Vec<Value>,visible:Option<usize>)->PyResult<Vec<Value>> {
    let mut output=Vec::new();
    for mut packet in packets {
        let start=packet.get("start").and_then(Value::as_u64).and_then(|value|usize::try_from(value).ok());
        let end=packet.get("end").and_then(Value::as_u64).and_then(|value|usize::try_from(value).ok());
        let (Some(start),Some(end))=(start,end) else {return Err(PyRuntimeError::new_err("invalid native numerical output range"));};
        if end<=start {return Err(PyRuntimeError::new_err("invalid native numerical output range"));}
        let shape=packet.get("shape").and_then(Value::as_array).ok_or_else(||PyRuntimeError::new_err("invalid native numerical output shape"))?;
        if shape.first().and_then(Value::as_u64)!=Some((end-start) as u64) {return Err(PyRuntimeError::new_err("native numerical output shape differs from range"));}
        let end=visible.map_or(end,|limit|end.min(limit));
        if end<=start {continue;}
        packet["end"]=Value::from(end);
        packet["shape"][0]=Value::from(end-start);
        output.push(packet);
    }
    Ok(output)
}
/// Coalescing descriptor geometry grants no access and advances no frontier.
fn single_token_packet(packets:Vec<Value>,visible:Option<usize>)->PyResult<Option<Value>> {
    let packets=clip_hidden_packets(packets,visible)?;
    let Some(mut first)=packets.first().cloned() else{return Ok(None);};
    if first["start"]!=0 {return Err(PyRuntimeError::new_err("token output terminal packet has an incomplete prefix"));}
    let mut end=first["end"].as_u64().ok_or_else(||PyRuntimeError::new_err("invalid token output end"))?;
    for packet in packets.iter().skip(1) {
        if packet["start"].as_u64()!=Some(end) || packet["field"]!=first["field"]
            || packet["shape"].as_array().map(|shape|&shape[1..])!=first["shape"].as_array().map(|shape|&shape[1..]) {
            return Err(PyRuntimeError::new_err("token output terminal packets are not one contiguous field"));
        }
        end=packet["end"].as_u64().ok_or_else(||PyRuntimeError::new_err("invalid token output end"))?;
    }
    first["end"]=Value::from(end);first["shape"][0]=Value::from(end);Ok(Some(first))
}
#[cfg(test)]
mod numerical_output_projection_tests {
    use super::*;
    #[test]
    fn eos_clips_only_visible_numeric_packet_rows() {
        let packets=vec![serde_json::json!({"field":"h","start":0,"end":3,"shape":[3,8]}),serde_json::json!({"field":"h","start":3,"end":6,"shape":[3,8]})];
        let clipped=clip_hidden_packets(packets.clone(),Some(4)).unwrap();
        assert_eq!(clipped[1]["end"],4);assert_eq!(clipped[1]["shape"][0],1);
        assert_eq!(clip_hidden_packets(packets.clone(),None).unwrap(),packets);
        assert_eq!(clip_hidden_packets(packets,Some(0)).unwrap(),Vec::<Value>::new());
    }
}

#[cfg(test)]
mod token_output_projection_tests {
    use super::*;
    #[test]
    fn terminal_single_packet_keeps_wire_contract_and_eos_limit() {
        let packets=vec![serde_json::json!({"field":"r","start":0,"end":3,"shape":[3,2,4]}),serde_json::json!({"field":"r","start":3,"end":6,"shape":[3,2,4]})];
        let value=single_token_packet(packets,Some(5)).unwrap().unwrap();
        assert_eq!(value,serde_json::json!({"field":"r","start":0,"end":5,"shape":[5,2,4]}));
    }
}
