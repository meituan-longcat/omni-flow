//! Request preparation retains its results before notifying a Python observer.
//! These guards hold original sequence/grant handles, never a second MM scope.
use crate::{client::{Client,error},forward::{Lease,Producer},grant::NativeGrant,sequence,kv_sequence};
use crate::sequence_cleanup::Failure as CopyFailure;
use omni_flow_data_flow_v2::{sdk::{RpcClient,kv_sequence::{KvLease,ForwardPurpose}},types::DataFlowError};
use omni_native_runtime::{io::StateMutex as Mutex};
use omni_native_runtime::bindings::{python::PythonBoundary as _};
use pyo3::{IntoPyObjectExt,prelude::*,exceptions::{PyRuntimeError,PyValueError}};
use serde_json::{Value,json};
use omni_flow_data_flow_v2::sdk::forward_projection::ComponentBindingProjection;
use pyo3::{sync::GILOnceCell, types::PyTuple};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

#[path="../../backends/sglang/native/forward_handoff/batch.rs"]
pub(crate) mod batch;
#[path="../../backends/sglang/native/forward_handoff/request_batch.rs"]
pub(crate) mod request_batch;

// Match the shared SDK switch, including its process-wide initialization.
fn forward_stage_diagnostics_enabled()->bool {
    omni_flow_data_flow_v2::sdk::history_diagnostics::enabled()
}

#[derive(Clone)]
enum HeldLease { Kv(Arc<KvLease>) }
impl HeldLease {
    async fn close(&self)->PyResult<()> {self.close_owned().await.map_err(error)}
    async fn close_owned(&self)->omni_flow_data_flow_v2::types::Result<()> {match self {
        Self::Kv(value)=>value.close_async().await.map(|_|()),
    }}
}
type NativeProducerGuard=omni_flow_data_flow_v2::sdk::forward_owner::ProducerGuard;
use omni_flow_data_flow_v2::sdk::forward_owner::{Lease as OwnedLease,Producer as OwnedProducer};
#[pyclass(name="NativeForwardProducerGuard")]
#[derive(Clone)]
pub struct ProducerGuard {inner:NativeProducerGuard}
impl Client {
    pub(crate) fn forward_producer_guard_impl(&self,py:Python<'_>,lease:Py<PyAny>,slots:Vec<u32>,pool:String)->PyResult<ProducerGuard> {
        let lease=OwnedLease::Kv(lease.extract::<PyRef<'_,kv_sequence::KvLease>>(py)?.inner.clone());
        Ok(ProducerGuard {inner:NativeProducerGuard::new(self.inner.clone(),lease,slots,pool)})
    }
}
impl ProducerGuard {
    pub(crate) fn from_native(inner:NativeProducerGuard)->Self {Self {inner}}
    pub(crate) fn native_handle(&self)->NativeProducerGuard {self.inner.clone()}
}
#[pymethods]
impl ProducerGuard {
    #[getter] fn closed(&self,py:Python<'_>)->bool {py.without_gil(||self.inner.closed())}
    fn defer_private_retirement(&self,py:Python<'_>,ticket:&str)->PyResult<bool> {
        py.without_gil(||self.inner.defer_private_retirement(ticket)).map_err(error)
    }
    fn retire_private_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.retire_private().await},|(),py|Ok(py.None()),error,||Ok(()))
    }
    fn prepare_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare().await},|(),py|Ok(py.None()),error,||Ok(()))
    }
    fn completion_templates_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.completion_templates().await},
            |value,py|value.into_py_any(py),error,||Ok(()))
    }
    #[getter] fn producer(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        match py.without_gil(||self.inner.producer()).map_err(error)? {
            OwnedProducer::Kv(value)=>Ok(Py::new(py,kv_sequence::KvProducer::new(value))?.into_any()),
        }
    }
    #[getter] fn capabilities_json(&self,py:Python<'_>)->PyResult<String> {
        py.without_gil(||self.inner.producer().and_then(|value|serde_json::to_string(value.capabilities()).map_err(DataFlowError::from))).map_err(error)
    }
    #[getter] fn ticket_json(&self,py:Python<'_>)->PyResult<String> {
        py.without_gil(||self.inner.producer().and_then(|value|value.ticket_json())).map_err(error)
    }
    #[pyo3(signature=(event_loop,port,cancel=false))]
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,cancel:bool)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.close(cancel).await},|(),py|Ok(py.None()),error,||Ok(()))
    }
}

// Immutable metadata projected once per original allocation owner. These rows
// contain no grants or lifecycle authority; every lookup still checks the live
// worker state before lending the same read-only Python tuple to the backend.
#[pyclass(frozen, get_all, name="NativeComponentPlacement")]
pub struct ComponentPlacement {
    component_index: usize,
    pool: String,
    rank: u32,
    slots: Py<PyTuple>,
    canonical_positions: Py<PyTuple>,
    position_space: String,
    resource_group: Option<String>,
    resource_kind: Option<String>,
    slot_roles: Option<Py<PyTuple>>,
    slot_access: Option<Py<PyTuple>>,
    registered_component: Option<String>,
}

// Receipt-derived labels only: unknown text remains data until the original
// validate boundary. Recognizing all four tokens here must not accept a token
// in the wrong role/access category or change serde's String error location.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PlacementLabel {
    Read,
    Write,
    Resident,
    Workspace,
    Unknown(Box<str>),
}
impl PlacementLabel {
    fn known(value: &str) -> Option<Self> {
        match value {
            "read" => Some(Self::Read), "write" => Some(Self::Write),
            "resident" => Some(Self::Resident), "workspace" => Some(Self::Workspace),
            _ => None,
        }
    }
    fn from_text(value: &str) -> Self {
        Self::known(value).unwrap_or_else(|| Self::Unknown(value.into()))
    }
    pub(crate) fn as_str(&self) -> &str {
        match self {
            Self::Read => "read", Self::Write => "write", Self::Resident => "resident",
            Self::Workspace => "workspace", Self::Unknown(value) => value,
        }
    }
}
impl<'de> serde::Deserialize<'de> for PlacementLabel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Mirror serde's StringVisitor (including bytes/UTF8 errors), rather
        // than a strict enum visitor which would reject before row validation.
        struct LabelVisitor;
        impl<'de> serde::de::Visitor<'de> for LabelVisitor {
            type Value = PlacementLabel;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a string")
            }
            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(PlacementLabel::from_text(value))
            }
            fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Self::Value, E> {
                Ok(PlacementLabel::known(&value).unwrap_or_else(|| PlacementLabel::Unknown(value.into_boxed_str())))
            }
            fn visit_bytes<E: serde::de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
                match std::str::from_utf8(value) {
                    Ok(value) => self.visit_str(value),
                    Err(_) => Err(E::invalid_value(serde::de::Unexpected::Bytes(value), &self)),
                }
            }
            fn visit_byte_buf<E: serde::de::Error>(self, value: Vec<u8>) -> Result<Self::Value, E> {
                match String::from_utf8(value) {
                    Ok(value) => self.visit_string(value),
                    Err(error) => Err(E::invalid_value(serde::de::Unexpected::Bytes(&error.into_bytes()), &self)),
                }
            }
        }
        deserializer.deserialize_string(LabelVisitor)
    }
}

#[derive(serde::Deserialize)]
pub(crate) struct PlacementFields {
    pub(crate) component_index: usize, pub(crate) pool: String, pub(crate) rank: u32,
    pub(crate) slots: Vec<usize>, pub(crate) canonical_positions: Vec<usize>, pub(crate) position_space: String,
    pub(crate) resource_group: Option<PlacementGroup>, pub(crate) slot_roles: Option<Vec<PlacementLabel>>,
    pub(crate) slot_access: Option<Vec<PlacementLabel>>, pub(crate) registered_component: Option<String>,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PlacementGroup {group_id: String, pub(crate) kind: String}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PlacementReceipt {pub(crate) components: Vec<PlacementFields>}

fn component_slots_wire(rows:impl serde::Serialize)->serde_json::Result<String> {
    // Serialize the original owned rows directly. json! would first rebuild
    // every slot number and access/role string before writing the same wire.
    serde_json::to_string(&std::collections::BTreeMap::from([("components",rows)]))
}

impl PlacementReceipt {
    fn parse(payload:&str,pools:&[String],rank:u32)->PyResult<Self> {
        Self::parse_owned(payload,pools,rank).map_err(error)
    }
    fn parse_owned(payload: &str, pools: &[String], rank: u32) -> omni_flow_data_flow_v2::types::Result<Self> {
        let value: Self = serde_json::from_str(payload)
            .map_err(|error| DataFlowError::Invalid((format!("invalid native component placement: {error}")).into()))?;
        value.validate(pools,rank)
    }
    // Called at the original placement boundary for both external wire and
    // locally generated typed projections, never during producer preparation.
    fn validate(self,pools:&[String],rank:u32)->omni_flow_data_flow_v2::types::Result<Self> {
        use std::collections::HashSet;
        let value=self;
        let mut seen = HashSet::new();
        let mut identities = HashSet::new();
        for row in &value.components {
            if !pools.contains(&row.pool) || !seen.insert(&row.pool)
                || !identities.insert(row.component_index) || row.rank != rank {
                return Err(DataFlowError::Invalid(("native component identity, pool or rank differs from worker registration").into()));
            }
            if row.slots.len() != row.canonical_positions.len()
                || row.slots.iter().collect::<HashSet<_>>().len() != row.slots.len()
                || row.canonical_positions.iter().collect::<HashSet<_>>().len() != row.canonical_positions.len()
                || !matches!(row.position_space.as_str(), "logical" | "writable") {
                return Err(DataFlowError::Invalid(("invalid native slots, canonical positions or position space").into()));
            }
            if let Some(group) = &row.resource_group {
                if group.group_id.is_empty() || group.group_id.chars().count() > 128
                    || !matches!(group.kind.as_str(), "token_pages" | "window_pages" | "state_slots" | "workspace_slots" | "arena_slots") {
                    return Err(DataFlowError::Invalid(("invalid native resource group identity or kind").into()));
                }
            }
            if let Some(roles) = &row.slot_roles {
                if row.resource_group.is_none() || roles.len() != row.slots.len()
                    || roles.iter().any(|role| !matches!(role.as_str(), "resident" | "workspace")) {
                    return Err(DataFlowError::Invalid(("native slot roles must cover the declared resource group slots").into()));
                }
            }
            if let Some(access) = &row.slot_access {
                if access.len() != row.slots.len()
                    || access.iter().any(|mode| !matches!(mode.as_str(), "read" | "write")) {
                    return Err(DataFlowError::Invalid(("native slot access must cover original assignment slots").into()));
                }
            }
            if row.registered_component.as_ref().is_some_and(String::is_empty) {
                return Err(DataFlowError::Invalid(("invalid registered component identity").into()));
            }
        }
        if seen.len() != pools.len() {
            return Err(DataFlowError::Invalid(("native component placements do not cover worker pools").into()));
        }
        Ok(value)
    }
    fn from_projections(rows:&[ComponentBindingProjection])->Self {
        use omni_flow_data_flow_v2::sdk::sequence::ResourceGroupKind;
        Self {components:rows.iter().map(|row|PlacementFields {
            component_index:row.component_index,pool:row.pool.clone(),rank:row.rank,
            slots:row.slots().map(|slot|slot as usize).collect(),canonical_positions:(0..row.len()).collect(),
            position_space:"logical".into(),registered_component:Some(row.registered_component.clone()),
            resource_group:row.resource_group.as_ref().map(|group|PlacementGroup {
                group_id:group.group_id.clone(),kind:match group.kind {
                    ResourceGroupKind::TokenPages=>"token_pages",ResourceGroupKind::WindowPages=>"window_pages",
                    ResourceGroupKind::StateSlots=>"state_slots",ResourceGroupKind::WorkspaceSlots=>"workspace_slots",
                    ResourceGroupKind::ArenaSlots=>"arena_slots",
                }.into(),
            }),
            slot_access:Some((0..row.len()).map(|position|PlacementLabel::from_text(row.access(position))).collect()),
            slot_roles:row.resident_slots.map(|_|(0..row.len()).map(|position|PlacementLabel::from_text(row.role(position).unwrap())).collect()),
        }).collect()}
    }
    fn into_python(self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let mut rows = Vec::with_capacity(self.components.len());
        for row in self.components {
            let (resource_group, resource_kind) = match row.resource_group {
                Some(group) => (Some(group.group_id), Some(group.kind)), None => (None, None),
            };
            rows.push(Py::new(py, ComponentPlacement {
                component_index: row.component_index, pool: row.pool, rank: row.rank,
                slots: PyTuple::new(py, row.slots)?.unbind(),
                canonical_positions: PyTuple::new(py, row.canonical_positions)?.unbind(),
                position_space: row.position_space, resource_group, resource_kind,
                slot_roles: row.slot_roles.map(|items| PyTuple::new(py, items.iter().map(PlacementLabel::as_str)).map(Bound::unbind)).transpose()?,
                slot_access: row.slot_access.map(|items| PyTuple::new(py, items.iter().map(PlacementLabel::as_str)).map(Bound::unbind)).transpose()?,
                registered_component: row.registered_component,
            })?);
        }
        Ok(PyTuple::new(py, rows)?.unbind())
    }
}

// Immutable allocation projection only. WorkerOwner never replaces its lease,
// pools or allocation receipt after preparation; binding spans changes only the
// active local view. Validity and access checks must run before every cache read.
enum ComponentSlots {
    Typed {rows:Vec<ComponentBindingProjection>,wire:Option<String>},
    // Frozen r25 Value-cache reference used only by local A/B tests.
    #[cfg(test)] Rows(Vec<Value>),
    Wire(String),
}
impl ComponentSlots {
    fn wire(&mut self)->serde_json::Result<String> {
        match self {
            Self::Typed {rows,wire}=>{
                if wire.is_none() {*wire=Some(component_slots_wire(&*rows)?);}
                Ok(wire.as_ref().unwrap().clone())
            },
            Self::Wire(wire)=>Ok(wire.clone()),
            #[cfg(test)] Self::Rows(rows)=>{
                let wire=component_slots_wire(&*rows)?;*self=Self::Wire(wire.clone());Ok(wire)
            },
        }
    }
    fn receipt(&self)->Option<PlacementReceipt> {
        match self {Self::Typed {rows,..}=>Some(PlacementReceipt::from_projections(rows)),_=>None}
    }
}
#[derive(Clone)]
struct PublicationOutcome {result:Result<(),CopyFailure>,compute_drained:bool,physical_drained:bool}
type PublicationReceipt=omni_native_runtime::io::receipt::Receipt<PublicationOutcome>;
struct WorkerPublicationReceipt {
    operation:u64,
    canonical:String,
    stream:Option<u64>,
    receipt:PublicationReceipt,
    activation:Option<Arc<Activation>>,
    source:Option<std::sync::Weak<crate::retained_forward::request_state::PreparedRequestState>>,
    final_context:Option<omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane>,
    publication_context:Option<omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane>,
    observed:bool,physical_drained:bool,
}
struct WorkerState {
request_mount:Option<WorkerRequestMount>,publication_cancelled:bool,completion_templates:Option<(usize,String,Vec<omni_flow_data_flow_v2::sdk::publication::CompletionTemplate>)>,component_slots:Option<ComponentSlots>,publication_receipts:Vec<WorkerPublicationReceipt>,output_copies:Vec<crate::grant::PreparedTensorCopy>,output_copy_failed:Option<CopyFailure>,output_copy_pending:bool,output_copy_uncertain:bool,state_group:Option<String>,frozen_sources:Vec<Arc<omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource>>,frozen_children:Vec<crate::frozen_child::FrozenChild>,span:Option<(usize,usize)>,canonical_slots:Vec<u32>,page_size:Option<usize>,cursor:Option<usize>,activation_start:Option<usize>,activation:Option<Arc<Activation>>,checkpoint_end:Option<usize>,checkpoint_failed:bool,checkpoint_pending:bool,checkpoint_ready:bool,attempted:bool,ready:bool,closed:bool,recorded:bool,recording:bool,recorded_grants:usize,stream:Option<u64>,lease:Option<HeldLease>,producer:Option<Producer>,grants:Vec<NativeGrant>,rank:u32,slots:Vec<u32>}
// A cached descriptor grants no access and cannot cache client/lease validity.
// Call only after the consumer's original worker-state/rank/pool checks.
fn check_kv_component_lease(state:&WorkerState)->omni_flow_data_flow_v2::types::Result<()> {
    match &state.lease {
        Some(HeldLease::Kv(lease))=>lease.check(),
        _=>Err(DataFlowError::Invalid("worker KV lease absent".into())),
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BindStreamError { NotReady, StreamChanged }
impl BindStreamError {
    fn into_python(self) -> PyErr {
        match self {
            Self::NotReady => PyRuntimeError::new_err("worker guard is not ready for compute"),
            Self::StreamChanged => PyValueError::new_err("prepared writer stream changed"),
        }
    }
}
fn check_stream_state(s: &WorkerState, stream: Option<u64>) -> Result<(), BindStreamError> {
    if !s.ready || s.closed || s.recording || s.recorded || s.checkpoint_pending
        || !s.output_copies.is_empty() || s.output_copy_pending || s.output_copy_failed.is_some() {
        return Err(BindStreamError::NotReady);
    }
    let stream = stream.unwrap_or(0);
    if s.stream.is_some_and(|old| old != stream) {
        return Err(BindStreamError::StreamChanged);
    }
    Ok(())
}
fn bind_stream_state(s: &mut WorkerState, stream: Option<u64>) -> Result<(), BindStreamError> {
    check_stream_state(s,stream)?;
    s.stream = Some(stream.unwrap_or(0));
    Ok(())
}
struct WorkerOwner {held:AtomicBool,component_placements:GILOnceCell<Py<PyTuple>>,registry:std::sync::Weak<crate::retained_forward::Registry>,publication_lane:Arc<omni_flow_data_flow_v2::sdk::publication::PublicationWriter<crate::sequence_cleanup::Failure>>,pool_owner:Option<Arc<omni_flow_data_flow_v2::sdk::pool_owner::NativePoolRegistry>>,client:Arc<RpcClient>,completions:Arc<crate::completion::Worker>,streams:Option<omni_native_runtime::cuda_stream::CudaStreams>,authority:String,ticket:String,capabilities:Vec<Value>,pools:Vec<String>,history:bool,import_lease:bool,ordinal:u32,host:bool,lane:Mutex<()>,mount_changed:omni_native_runtime::io::Notify,state:Mutex<WorkerState>}
#[pyclass(name="NativeForwardWorkerGuard")]
#[derive(Clone)]
pub struct WorkerGuard {inner:Arc<WorkerOwner>}
impl WorkerGuard {
    /// Capture the original activation before scheduling its native wait. A
    /// later activation cannot satisfy a management request for this one.
    pub(crate) fn quiescence_owned(&self)->omni_flow_data_flow_v2::types::Result<std::pin::Pin<Box<dyn std::future::Future<Output=Result<(),crate::sequence_cleanup::Failure>>+Send>>> {
        let activation=self.inner.state.lock().activation.clone()
            .ok_or_else(||DataFlowError::Invalid("writer has no activation checkpoint".into()))?;
        let owner=self.inner.clone();
        Ok(Box::pin(async move {
            let mut failures=vec![];
            if let Err(error)=owner.wait_activation_quiesce_owned(&activation, false).await {failures.push(error);}
            let _lane=owner.lane.lock_async().await;
            if let Err(error)=owner.observe_activation_publications_native(&activation).await {failures.push(error);}
            crate::sequence_cleanup::Failure::combine("writer quiescence failed",failures,false)
        }))
    }
    pub(crate) fn has_request_mount_owned(&self) -> bool {
        let state = self.inner.state.lock();
        !state.closed && !state.recorded && state.request_mount.is_some()
    }
    pub(crate) async fn wait_unmounted_and_drain_native(&self, close: bool) -> Result<bool, crate::sequence_cleanup::Failure> {
        loop {
            let mut notified = Box::pin(self.inner.mount_changed.notified());
            notified.as_mut().enable();
            let mounted = {
                let state = self.inner.state.lock();
                !state.closed && !state.recorded && state.request_mount.is_some()
            };
            if !mounted {
                break;
            }
            notified.await;
        }
        self.record_completion_owned()?;
        self.drain_native(close).await
    }
    pub(crate) async fn prepare_owned(&self)->PyResult<()> {self.prepare_native().await.map_err(crate::sequence_cleanup::Failure::into_python)}
    pub(crate) async fn prepare_native(&self)->Result<(),crate::sequence_cleanup::Failure> {self.inner.prepare_native().await}
    /// On physical completion, report whether a planned publication was cancelled.
    pub(crate) async fn drain_owned(&self,close:bool)->PyResult<bool> {self.drain_native(close).await.map_err(crate::sequence_cleanup::Failure::into_python)}
    pub(crate) async fn drain_native(&self,close:bool)->Result<bool,crate::sequence_cleanup::Failure> {self.inner.drain_writer_native(close).await}
    pub(crate) async fn drain_native_settled(&self,close:bool)->Result<(bool,Vec<crate::sequence_cleanup::Failure>),crate::sequence_cleanup::Failure> {self.inner.drain_writer_settled_native(close).await}
    pub(crate) async fn finish_private_owned(&self)->PyResult<()> {self.finish_private_native().await.map_err(crate::sequence_cleanup::Failure::into_python)}
    pub(crate) async fn finish_private_native(&self)->Result<(),crate::sequence_cleanup::Failure> {self.inner.finish_private_native().await}
    pub(crate) async fn finish_private_settled_native(&self)->Result<Vec<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure> {self.inner.finish_private_settled_native().await}
}
// A request projection is shared across its real owners. For held writers the
// existing activation receipt is the incarnation; no request/rid lookup map is
// introduced. A normal request writer has one lifetime and uses None.
struct WorkerRequestMount {
    request: Arc<crate::retained_forward::request_state::PreparedRequestState>,
    activation: Option<Arc<Activation>>,
    submissions_closed: bool,
}
impl WorkerRequestMount {
    fn can_remount(&self,
        request:&Arc<crate::retained_forward::request_state::PreparedRequestState>,
        activation:&Option<Arc<Activation>>)->bool {
        self.matches(request,activation) || (Arc::ptr_eq(&self.request,request)
            && self.activation.is_none() && activation.is_some())
    }
    fn close_submissions(&mut self,
        request:&Arc<crate::retained_forward::request_state::PreparedRequestState>,
        activation:&Option<Arc<Activation>>)->omni_flow_data_flow_v2::types::Result<()> {
        if !self.matches(request,activation) {
            return Err(DataFlowError::Stale("submission closure request mount changed".into()));
        }
        self.submissions_closed=true;
        Ok(())
    }
    fn matches(
        &self,
        request: &Arc<crate::retained_forward::request_state::PreparedRequestState>,
        activation: &Option<Arc<Activation>>,
    ) -> bool {
        Arc::ptr_eq(&self.request, request) && same_activation(&self.activation, activation)
    }
}
impl WorkerGuard {
    /// Register a newly accepted writer before starting preparation IO. A failed
    /// import then remains in the original worker ledger for terminal drain.
    /// This does not make it a held writer or permit held lookup to borrow it.
    pub(crate) fn register_accepted(&self)->PyResult<()> {self.register_accepted_owned().map_err(error)}
    pub(crate) fn register_accepted_owned(&self) -> omni_flow_data_flow_v2::types::Result<()> {
        let state = self.inner.state.lock();
        if state.closed {
            return Err(DataFlowError::Invalid(("cannot accept a closed worker").into()));
        }
        let registry = self
            .inner
            .registry
            .upgrade()
            .ok_or_else(|| DataFlowError::Invalid(("worker registry closed").into()))?;
        let _admission=registry.admit_registration_owned()?;
        let mut workers = registry.workers.lock();
        let key = (self.inner.ticket.clone(), state.rank);
        if workers
            .get(&key)
            .is_some_and(|old| !Arc::ptr_eq(&old.inner, &self.inner))
        {
            return Err(DataFlowError::Invalid(("writer identity already has another owner").into()));
        }
        workers.entry(key).or_insert_with(|| self.clone());
        Ok(())
    }

    pub(crate) fn mount_request(&self,request:&Arc<crate::retained_forward::request_state::PreparedRequestState>,activation:Option<&WorkerActivation>)->PyResult<()> {
        self.mount_request_owned(request,activation).map_err(error)
    }
    pub(crate) fn mount_request_owned(
        &self,
        request: &Arc<crate::retained_forward::request_state::PreparedRequestState>,
        activation: Option<&WorkerActivation>,
    ) -> omni_flow_data_flow_v2::types::Result<()> {
        request.mount_if_open_owned(|| {
            let mut state = self.inner.state.lock();
            if state.closed {
                return Err(DataFlowError::Invalid(("cannot mount a closed worker").into()));
            }
            let incarnation = match activation {
                Some(receipt) => {
                    if !Arc::ptr_eq(&receipt.owner, &self.inner)
                        || receipt.activation.completed.load(Ordering::Acquire)
                        || !state
                            .activation
                            .as_ref()
                            .is_some_and(|current| Arc::ptr_eq(current, &receipt.activation))
                    {
                        return Err(DataFlowError::Invalid(("request mount requires this worker's current activation").into()));
                    }
                    Some(receipt.activation.clone())
                }
                None if self.inner.held.load(Ordering::Acquire) => {
                    return Err(DataFlowError::Invalid(("held worker request requires its exact activation").into()));
                }
                None => None,
            };
            if let Some(previous) = &state.request_mount {
                if !previous.can_remount(request, &incarnation) {
                    return Err(DataFlowError::Invalid(("worker already carries another request projection").into()));
                }
            }
            let registry = self
                .inner
                .registry
                .upgrade()
                .ok_or_else(|| DataFlowError::Invalid(("worker registry closed").into()))?;
            let key = (self.inner.ticket.clone(), state.rank);
            let _admission=registry.admit_registration_owned()?;
        let mut workers = registry.workers.lock();
            if workers
                .get(&key)
                .is_some_and(|previous| !Arc::ptr_eq(&previous.inner, &self.inner))
            {
                return Err(DataFlowError::Invalid(("writer identity already has another owner").into()));
            }
            workers.entry(key).or_insert_with(|| self.clone());
            let submissions_closed=state.request_mount.as_ref().is_some_and(|old|old.submissions_closed);
            state.request_mount = Some(WorkerRequestMount {
                request: request.clone(),
                activation: incarnation,
                submissions_closed,
            });
            Ok(())
        })
    }

    /// Close this original mount before taking its accepted submission snapshot.
    /// This is a generate-terminal boundary, never a per-token checkpoint wait.
    pub(crate) fn close_request_publication_submissions_owned(&self,
        request:&Arc<crate::retained_forward::request_state::PreparedRequestState>,activation:Option<&WorkerActivation>)
        ->omni_flow_data_flow_v2::types::Result<std::pin::Pin<Box<dyn std::future::Future<Output=Result<Vec<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure>>+Send>>> {
        if activation.is_some_and(|value|!Arc::ptr_eq(&value.owner,&self.inner)) {
            return Err(DataFlowError::Stale("submission closure belongs to another worker".into()));
        }
        let expected=activation.map(|value|value.activation.clone());
        let receipts={
            let mut state=self.inner.state.lock();
            match state.request_mount.as_mut() {
                Some(mount) if mount.matches(request,&expected)
                    || (request.compute_admission_closed() && mount.can_remount(request,&expected)) => {
                    mount.submissions_closed=true;
                }
                None if request.compute_admission_closed() => {}
                _ => {
                    return Err(DataFlowError::Stale("submission closure request mount changed".into()));
                }
            }
            state.publication_receipts.iter().filter(|entry|
                request_publication_receipt_matches(entry.source.as_ref(),entry.activation.as_ref(),request,expected.as_ref()))
                .map(|entry|(entry.operation,entry.receipt.clone())).collect::<Vec<_>>()
        };
        let owner=self.inner.clone();
        Ok(Box::pin(async move {
            let _lane=owner.lane.lock_async().await;
            owner.observe_publication_receipts_separated(true,receipts).await
        }))
    }
    pub(crate) fn unmount_request(&self,request:&Arc<crate::retained_forward::request_state::PreparedRequestState>,activation:Option<&WorkerActivation>)->PyResult<()> {
        self.unmount_request_owned(request,activation).map_err(error)
    }
    pub(crate) fn unmount_request_owned(
        &self,
        request: &Arc<crate::retained_forward::request_state::PreparedRequestState>,
        activation: Option<&WorkerActivation>,
    ) -> omni_flow_data_flow_v2::types::Result<()> {
        if !request.is_retired() {
            return Err(DataFlowError::Invalid(("request has not physically retired").into()));
        }
        let (removed, closed, rank, wake_activation) = {
            let mut state = self.inner.state.lock();
            let incarnation = activation.map(|receipt| receipt.activation.clone());
            if activation.is_some_and(|receipt| !Arc::ptr_eq(&receipt.owner, &self.inner)) {
                return Err(DataFlowError::Invalid(("terminal receipt belongs to another worker").into()));
            }
            let matches = state
                .request_mount
                .as_ref()
                .is_some_and(|mounted| mounted.matches(request, &incarnation)
                    || (request.compute_admission_closed() && mounted.can_remount(request, &incarnation)));
            let removed = if matches {
                state.request_mount.take()
            } else {
                None
            };
            let wake = removed.as_ref().and_then(|_| state.activation.clone());
            (
                removed,
                state.closed,
                state.rank,
                wake,
            )
        };
        if let Some(activation) = wake_activation {
            activation.changed.notify_waiters();
        }
        if removed.is_some() {
            self.inner.mount_changed.notify_waiters();
        }
        // A stale receipt cannot remove a later mount or its Registry anchor.
        if removed.is_some() && closed {
            if let Some(registry) = self.inner.registry.upgrade() {
                let removed_owner = {
                    let mut workers = registry.workers.lock();
                    let key = (self.inner.ticket.clone(), rank);
                    if workers
                        .get(&key)
                        .is_some_and(|current| Arc::ptr_eq(&current.inner, &self.inner))
                    {
                        workers.remove(&key)
                    } else {
                        None
                    }
                };
                drop(removed_owner);
            }
        }
        drop(removed);
        Ok(())
    }
}
fn same_activation(a: &Option<Arc<Activation>>, b: &Option<Arc<Activation>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}
// A receipt of one activation on the original worker. It does not own a new
// MM operation; only that worker can confirm the original grant checkpoints.
struct Activation {
    completed: AtomicBool,
    changed: omni_native_runtime::io::Notify,
}
// Unscoped initial work still belongs to this original writer's drain. Once
// activations exist, an old activation must never join its successor's work.
fn publication_in_activation(origin:Option<&Arc<Activation>>,expected:&Arc<Activation>)->bool {
    origin.is_none_or(|actual|Arc::ptr_eq(actual,expected))
}
#[cfg(test)]
mod publication_activation_tests {
    use super::*;
    #[test]
    fn original_activation_drain_excludes_successor_but_keeps_initial_work() {
        let original=Arc::new(Activation {completed:AtomicBool::new(false), changed: omni_native_runtime::io::Notify::new()});
        let successor=Arc::new(Activation {completed:AtomicBool::new(false), changed: omni_native_runtime::io::Notify::new()});
        let receipts=[None,Some(original.clone()),Some(successor.clone())];
        original.completed.store(true,Ordering::Release);
        let selected:Vec<_>=receipts.iter().enumerate()
            .filter(|(_,origin)|publication_in_activation(origin.as_ref(),&original))
            .map(|(index,_)|index).collect();
        assert_eq!(selected,vec![0,1]);
        assert!(!publication_in_activation(Some(&original),&successor));
    }
}
#[pyclass(name="NativeWorkerActivation")]
#[derive(Clone)]
pub struct WorkerActivation {owner:Arc<WorkerOwner>,activation:Arc<Activation>}
impl WorkerActivation {
    pub(crate) fn record_checkpoint_native(&self,end:usize)->PyResult<()> {self.record_checkpoint_owned(end).map_err(error)}
    pub(crate) fn record_checkpoint_owned(&self,end:usize)->omni_flow_data_flow_v2::types::Result<()> {
        self.owner.record_activation_checkpoint_owned(&self.activation,end,None)
    }
    pub(crate) async fn wait_owned(&self)->PyResult<()> {self.wait_native().await.map_err(crate::sequence_cleanup::Failure::into_python)}
    pub(crate) async fn wait_native(&self)->Result<(),crate::sequence_cleanup::Failure> {self.owner.wait_activation_checkpoint_owned(&self.activation).await}
    pub(crate) async fn wait_native_settled(&self)->Result<Vec<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure> {self.owner.wait_activation_checkpoint_settled_owned(&self.activation).await}
}
#[pymethods]
impl WorkerActivation {
    /// Local projection of the original writer's physically joined cursor.
    /// A stale activation cannot authorize preservation on a later request.
    fn preserves_state(&self,py:Python<'_>,group_id:&str)->PyResult<bool> {
        py.without_gil(|| {
            let state=self.owner.state.lock();
            if self.activation.completed.load(Ordering::Acquire)
                || !state.activation.as_ref().is_some_and(|current|Arc::ptr_eq(current,&self.activation))
                || !state.ready || state.closed || state.recorded || state.recording
                || state.checkpoint_pending || state.checkpoint_failed {
                return Err(PyRuntimeError::new_err("state preservation requires the current active writer"));
            }
            if state.state_group.as_deref()!=Some(group_id) {
                return Err(PyValueError::new_err("state preservation group differs from native writer"));
            }
            Ok(state.cursor.is_some() && state.cursor==state.activation_start)
        })
    }
    #[pyo3(signature=(end,stream=None))]
    fn record_checkpoint(&self,py:Python<'_>,end:usize,stream:Option<u64>)->PyResult<()> {
        py.without_gil(||self.owner.record_activation_checkpoint(&self.activation,end,stream))
    }
    fn wait_checkpoint_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let this=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            this.owner.wait_activation_checkpoint(&this.activation).await
        },|(),py|Ok(py.None()),|error:PyErr|error,||Ok(()))
    }
}

/// Restricted compute publication handle. Sequence versions, snapshots and
/// writer generations stay in the original native owner, never in Req fields.
#[pyclass(name="NativePreparedPublication")]
#[derive(Clone)]
pub struct PreparedPublication {inner:Arc<WorkerOwner>}
impl PreparedPublication {
    pub(crate) fn lease(&self,py:Python<'_>)->PyResult<Lease> {
        py.without_gil(|| {
            let state=self.inner.state.lock();
            if !state.ready || state.closed || state.recorded {
                return Err(PyRuntimeError::new_err("prepared publication owner is not active"));
            }
            match state.lease.as_ref() {
                Some(HeldLease::Kv(lease))=>Ok(Lease::Kv(lease.clone())),
                None=>Err(PyRuntimeError::new_err("worker is not a publication owner")),
            }
        })
    }
}
#[pymethods]
impl PreparedPublication {
    /// Local descriptor planning only. Every receiving rank asynchronously
    /// admits the same exact child before importing its physical completion.
    #[pyo3(signature=(slots,pool,parent))]
    fn plan(&self,py:Python<'_>,slots:Vec<u32>,pool:Option<String>,parent:u64)->PyResult<(Py<PyAny>,String)> {
        let original=py.without_gil(||self.inner.state.lock().producer.clone())
            .ok_or_else(||PyRuntimeError::new_err("publication delegate has no original producer"))?;
        let Producer::Kv(value)=&original;
        let actual=value.inner.operation;
        if parent!=actual {return Err(PyValueError::new_err("planned publication parent differs from original writer"));}
        let producer=match self.lease(py)? {
            Lease::Kv(lease)=>Producer::Kv(kv_sequence::KvProducer::new(py.without_gil(||match pool.as_deref() {
                Some(pool)=>lease.plan_publication_for_pool(slots,pool,parent),
                None=>lease.plan_publication_for_pools(slots,&[],parent),
            }).map_err(error)?)),
        };
        let Producer::Kv(value)=&producer;
        let plan=value.inner.publication_plan.as_ref()
            .ok_or_else(||PyRuntimeError::new_err("publication plan missing"))?;
        let descriptor=serde_json::to_string(plan).map_err(|e|PyValueError::new_err(e.to_string()))?;
        Ok((producer.into_python(py)?,descriptor))
    }
    fn publish_prefill(&self,py:Python<'_>,history_end:usize,kv_start:usize,kv_end:usize,
        producers:Vec<Py<PyAny>>,slots:Vec<u32>,page_ids:Vec<u64>)->PyResult<Py<PyAny>> {
        let _ = (history_end, kv_start, kv_end);
        match self.lease(py)? {
            Lease::Kv(lease)=> {
                let producers=producers.iter().map(|value|value.extract::<PyRef<'_,kv_sequence::KvProducer>>(py)).collect::<PyResult<Vec<_>>>()?;
                Ok(Py::new(py,kv_sequence::KvLease {inner:lease}.publish_token_queued(producers,slots,page_ids)?)?.into_any())
            },
        }
    }
}
/// Native handles of the original client, captured before accepted preparation.
/// This factory creates no request/lease and never discovers a compute stream.
#[derive(Clone)]
pub(crate) struct WorkerFactory {
    registry: Arc<crate::retained_forward::Registry>,
    client: Arc<RpcClient>,
    completions: Arc<crate::completion::Worker>,
    streams: Option<omni_native_runtime::cuda_stream::CudaStreams>,
    pool_owner: Option<Arc<omni_flow_data_flow_v2::sdk::pool_owner::NativePoolRegistry>>,
}
impl WorkerFactory {
    pub(crate) fn attach_context(&self, ordinal: u32, host: bool) -> crate::forward::Attach {
        crate::forward::Attach::new(self.client.clone(), self.completions.clone(), ordinal, host)
    }
    pub(crate) fn held(&self,ticket:&str,rank:u32)->PyResult<Option<WorkerGuard>> {self.held_owned(ticket,rank).map_err(error)}
    pub(crate) fn held_owned(&self, ticket: &str, rank: u32) -> omni_flow_data_flow_v2::types::Result<Option<WorkerGuard>> {
        Ok(self.accepted_owned(ticket,rank)?.filter(|guard| guard.inner.held.load(Ordering::Acquire)))
    }
    /// Management drains every accepted writer, including activation-only ones.
    /// Reuse admission still requires held_owned and its stronger held contract.
    pub(crate) fn accepted_owned(&self,ticket:&str,rank:u32)->omni_flow_data_flow_v2::types::Result<Option<WorkerGuard>> {
        self.client.owner()?;
        let guard = self
            .registry
            .workers
            .lock()
            .get(&(ticket.to_owned(), rank))
            .cloned();
        Ok(guard)
    }
    pub(crate) fn create(&self,authority:String,ticket:String,capabilities:String,pools:Vec<String>,rank:u32,ordinal:u32,host:bool,sequence_has_history:bool,import_lease:bool)->PyResult<WorkerGuard> {
        self.create_owned(authority,ticket,capabilities,pools,rank,ordinal,host,sequence_has_history,import_lease).map_err(error)
    }
    pub(crate) fn create_owned(
        &self,
        authority: String,
        ticket: String,
        capabilities: String,
        pools: Vec<String>,
        rank: u32,
        ordinal: u32,
        host: bool,
        sequence_has_history: bool,
        import_lease: bool,
    ) -> omni_flow_data_flow_v2::types::Result<WorkerGuard> {
        let parsed_capabilities: Vec<Value> = serde_json::from_str(&capabilities)
            .map_err(|parse_error| DataFlowError::Invalid(parse_error.to_string()))?;
        self.create_with_capabilities_owned(
            authority,
            ticket,
            parsed_capabilities,
            pools,
            rank,
            ordinal,
            host,
            sequence_has_history,
            import_lease,
        )
    }
    pub(crate) fn create_with_capabilities_owned(
        &self,
        authority: String,
        ticket: String,
        capabilities: Vec<Value>,
        pools: Vec<String>,
        rank: u32,
        ordinal: u32,
        host: bool,
        sequence_has_history: bool,
        import_lease: bool,
    ) -> omni_flow_data_flow_v2::types::Result<WorkerGuard> {
        if pools.is_empty() {
            return Err(DataFlowError::Invalid(("worker handoff requires local pools").into()));
        }
        if sequence_has_history {
            return Err(DataFlowError::Invalid("history_info has been removed; worker handoff requires sequence_has_history=false".into()));
        }
        let pool_owner = self.pool_owner.clone();
        Ok(WorkerGuard {
            inner: Arc::new(WorkerOwner {
                held: AtomicBool::new(false),
                pool_owner,
                component_placements: GILOnceCell::new(),
                registry: Arc::downgrade(&self.registry),
                publication_lane: omni_flow_data_flow_v2::sdk::publication::PublicationWriter::new(
                )
                ?,
                client: self.client.clone(),
                completions: self.completions.clone(),
                streams: self.streams.clone(),
                authority,
                ticket,
                capabilities,
                pools,
                history: sequence_has_history,
                import_lease,
                ordinal,
                host,
                lane: Mutex::new(()),
                mount_changed: omni_native_runtime::io::Notify::new(),
                state: Mutex::new(WorkerState {
                    request_mount: None,
                    publication_cancelled: false,
                    completion_templates: None,
                    component_slots: None,
                    publication_receipts: Vec::new(),
                    output_copies: Vec::new(),
                    output_copy_failed: None,
                    output_copy_pending: false,
                    output_copy_uncertain: false,
                    state_group: None,
                    frozen_sources: Vec::new(),
                    frozen_children: Vec::new(),
                    span: None,
                    canonical_slots: vec![],
                    page_size: None,
                    cursor: None,
                    activation_start: None,
                    activation: None,
                    checkpoint_end: None,
                    checkpoint_failed: false,
                    checkpoint_pending: false,
                    checkpoint_ready: false,
                    attempted: false,
                    ready: false,
                    closed: false,
                    recorded: false,
                    recording: false,
                    recorded_grants: 0,
                    stream: None,
                    lease: None,
                    producer: None,
                    grants: vec![],
                    rank,
                    slots: vec![],
                }),
            }),
        })
    }
}
impl Client {
    pub(crate) fn worker_factory(&self,resources:Option<&crate::resources::NativeResources>)->PyResult<WorkerFactory> {
        self.worker_factory_owned(resources).map_err(error)
    }
    pub(crate) fn worker_factory_owned(
        &self,
        resources: Option<&crate::resources::NativeResources>,
    ) -> omni_flow_data_flow_v2::types::Result<WorkerFactory> {
        let pool_owner = resources.map(|resources| resources.native_pool_owner());
        if let Some(owner) = &pool_owner {
            owner.validate_client(&self.inner)?;
        }
        Ok(WorkerFactory {
            registry: self.retained_forwards.clone(),
            client: self.inner.clone(),
            completions: self.completions.clone(),
            streams: self.streams.get().cloned(),
            pool_owner,
        })
    }
    pub(crate) fn forward_worker_guard_impl(
        &self,
        authority: String,
        ticket: String,
        capabilities: String,
        pools: Vec<String>,
        rank: u32,
        ordinal: u32,
        host: bool,
        sequence_has_history: bool,
        import_lease: bool,
        resources: Option<&crate::resources::NativeResources>,
    ) -> PyResult<WorkerGuard> {
        self.worker_factory(resources)?.create(
            authority,
            ticket,
            capabilities,
            pools,
            rank,
            ordinal,
            host,
            sequence_has_history,
            import_lease,
        )
    }
}
fn check_worker_publication_owned(owner:&WorkerOwner,plan:&omni_flow_data_flow_v2::sdk::publication::PublicationPlan,rank:u32)->omni_flow_data_flow_v2::types::Result<()> {
    omni_flow_data_flow_v2::sdk::forward_projection::check_worker_publication(&owner.authority,&owner.ticket,&owner.pools,owner.history,plan,rank)
}
fn check_worker_publication(owner:&WorkerOwner,plan:&omni_flow_data_flow_v2::sdk::publication::PublicationPlan,rank:u32)->PyResult<()> {
    omni_flow_data_flow_v2::sdk::forward_projection::check_worker_publication(&owner.authority,&owner.ticket,&owner.pools,owner.history,plan,rank).map_err(error)
}

impl WorkerOwner {
    fn reserve_output_flush(&self)->PyResult<()> {
        let mut state=self.state.lock();
        if !state.ready || state.closed || state.recorded || state.recording
            || state.checkpoint_pending || state.output_copy_pending
            || state.output_copy_failed.is_some() || state.output_copies.is_empty() {
            return Err(PyRuntimeError::new_err("interval capture requires staged copies on an active worker"));
        }
        state.output_copy_pending=true;
        Ok(())
    }
    async fn flush_output_copies(&self)->PyResult<()> {
        self.flush_output_copies_with_fence().await.0.map_err(CopyFailure::into_python)
    }
    async fn flush_output_copies_owned(&self)->omni_flow_data_flow_v2::types::Result<()> {
        self.flush_output_copies_with_fence().await.0.map_err(CopyFailure::into_native)
    }
    async fn flush_output_copies_with_fence(&self)->(Result<(),CopyFailure>,bool) {
        let _lane=self.lane.lock_async().await;
        let (result,physical)=self.drain_output_copies_locked_outcome().await;
        (result.and_then(|failure|failure.map_or(Ok(()),Err)),physical)
    }

    fn record_activation_checkpoint(&self,activation:&Arc<Activation>,end:usize,stream:Option<u64>)->PyResult<()> {
        self.record_activation_checkpoint_owned(activation,end,stream).map_err(error)
    }
    fn record_activation_checkpoint_owned(&self,activation:&Arc<Activation>,end:usize,stream:Option<u64>)->omni_flow_data_flow_v2::types::Result<()> {
            let mut state = self.state.lock();
            if activation.completed.load(Ordering::Acquire)
                || !state.activation.as_ref().is_some_and(|current| Arc::ptr_eq(current, activation)) {
                return Err(DataFlowError::Invalid(("checkpoint belongs to a different or completed activation").into()));
            }
            if !state.ready || !state.checkpoint_ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                return Err(DataFlowError::Invalid(("checkpoint requires a prepared live writer").into()));
            }
            let start = state.activation_start.ok_or_else(|| DataFlowError::Invalid(("writer activation has not begun").into()))?;
            if end < start { return Err(DataFlowError::Invalid(("writer checkpoint cannot rewind its accepted cursor").into())); }
            if state.span.is_some_and(|(_,stop)|end>stop) {
                return Err(DataFlowError::Invalid(("writer checkpoint exceeds original span").into()));
            }
            let stream = stream.or(state.stream).unwrap_or(0);
            if state.stream.is_some_and(|bound| bound != stream) {
                return Err(DataFlowError::Invalid(("checkpoint stream differs from prepared compute stream").into()));
            }
            // Keep compute excluded after partial event-record failure. Terminal
            // completion remains available and drains the original grants.
            state.checkpoint_pending = true;
            state.checkpoint_end = Some(end);
            state.checkpoint_failed = true;
            for grant in &state.grants { grant.record_checkpoint_owned(stream)?; }
            state.checkpoint_failed = false;
            activation.changed.notify_waiters();
            Ok(())
    }

    async fn prepare_with_workspaces(self:Arc<Self>, preparations:Vec<crate::retained_forward::WorkspacePreparation>)->PyResult<()> {
        type Work=std::pin::Pin<Box<dyn std::future::Future<Output=PyResult<()>>+Send>>;
        let work:Vec<Work>=vec![Box::pin(async move {self.prepare().await}),
            Box::pin(crate::retained_forward::prepare_workspaces(preparations))];
        let outcomes=omni_native_runtime::task::collect_bounded(work,std::num::NonZeroUsize::new(2).unwrap()).await;
        for outcome in outcomes {outcome?;}Ok(())
    }
    async fn prepare(&self)->PyResult<()> {self.prepare_native().await.map_err(crate::sequence_cleanup::Failure::into_python)}
    async fn prepare_native(&self)->Result<(),crate::sequence_cleanup::Failure> {
        let diagnostic=forward_stage_diagnostics_enabled();
        let begin=std::time::Instant::now();
        let _lane=self.lane.lock_async().await;
        {let mut s=self.state.lock();if s.closed {return Err((DataFlowError::Invalid(("worker guard closed").into())).into());}if s.ready {return Ok(());}if s.attempted {return Err((DataFlowError::Invalid(("worker preparation failed; close original guard").into())).into());}s.attempted=true;}
        let (component_rows, allow_empty_caps)={
            let authority=serde_json::from_str(&self.authority).map_err(|e|DataFlowError::Invalid((e.to_string()).into()))?;
            let lease=KvLease::import_forward_for_pool(self.client.clone(),authority,&self.pools[0])?;
            self.state.lock().lease=Some(HeldLease::Kv(lease.clone()));
            let rows=lease.local_component_bindings_typed(&self.pools)?;
            let rank=rows[0].rank;
            if rows.iter().any(|row|row.rank!=rank) {
                return Err((DataFlowError::Invalid(("worker component pools have different participant ranks").into())).into());
            }
            let slots=if rows.iter().all(|row|row.slots().eq(rows[0].slots())) {
                rows[0].slots().collect()
            } else {Vec::new()};
            {let mut s=self.state.lock();
                if s.rank!=rank {return Err((DataFlowError::Invalid(("worker participant rank differs from its accepted owner").into())).into());}
                s.slots=slots;}
            if self.import_lease {
                let ticket=serde_json::from_str(&self.ticket).map_err(|e|DataFlowError::Invalid((e.to_string()).into()))?;
                self.state.lock().producer=Some(Producer::Kv(kv_sequence::KvProducer::new(lease.import_producer(ticket)?)));
            }
            let allow_empty = lease.is_striped_unallocated_pools(&self.pools)?;
            (Some(rows), allow_empty)
        };
        let imported=std::time::Instant::now();
        let values=self.capabilities.clone();
        let rank=self.state.lock().rank;
        let caps=if allow_empty_caps {
            crate::forward::select_owned_optional(values,Some(rank))?
        } else {
            crate::forward::select_owned(values,Some(rank))?
        };
        let context=crate::forward::Attach::new(self.client.clone(),self.completions.clone(),self.ordinal,self.host);
        let selected=std::time::Instant::now();
        let count=caps.len();
        let request=caps.first().map(|cap|cap.request).unwrap_or(0);
        let results=context.selected_with_error(caps,std::convert::identity).await;
        let attached=std::time::Instant::now();
        let mut failures=Vec::new();
        for result in results {match result {
            Ok(grant)=>{let authorized=grant.authorize_owned();self.state.lock().grants.push(grant);if let Err(error)=authorized {failures.push(error.into());}},
            Err(error)=>failures.push(error.into()),
        }}
        crate::sequence_cleanup::Failure::combine("worker preparation failed",failures,false)?;
        {
            let mut state=self.state.lock();
            // Only the original successful preparation publishes this geometry.
            // Producer import, attach and authorize failures leave it absent.
            // History retains its existing lazy projection path.
            if let Some(rows)=component_rows {state.component_slots=Some(ComponentSlots::Typed {rows,wire:None});}
            state.ready=true;
        }
        if diagnostic {let line=format!("[detail.worker.prepare] request={} rank={} count={} import_ms={:.3} select_ms={:.3} attach_ms={:.3} authorize_ms={:.3}\n",request,rank,count,imported.duration_since(begin).as_secs_f64()*1000.,selected.duration_since(imported).as_secs_f64()*1000.,attached.duration_since(selected).as_secs_f64()*1000.,attached.elapsed().as_secs_f64()*1000.);let _=std::io::Write::write_all(&mut std::io::stderr().lock(),line.as_bytes());}
        Ok(())
    }
    async fn drain_writer(&self,close:bool)->PyResult<bool> {
        self.drain_writer_native(close).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    async fn drain_writer_native(&self,close:bool)->Result<bool,crate::sequence_cleanup::Failure> {
        let _lane=self.lane.lock_async().await;
        self.wait_locked_native(close).await?;
        Ok(self.state.lock().publication_cancelled)
    }
    async fn drain_writer_settled_native(&self,close:bool)->Result<(bool,Vec<crate::sequence_cleanup::Failure>),crate::sequence_cleanup::Failure> {
        let _lane=self.lane.lock_async().await;
        let settled=self.wait_locked_settled_native(close).await?;
        Ok((self.state.lock().publication_cancelled,settled))
    }
    async fn wait(&self,close:bool)->PyResult<()> {
        let cancelled = self.drain_writer(close).await?;
        // Preserve the logical outcome even on repeated close. Physical close
        // above still retires every admitted sibling and the original grants.
        if cancelled {Err(error(DataFlowError::Cancelled))}else{Ok(())}
    }
    async fn finish_private_and_close(&self)->PyResult<()> {
        self.finish_private_native().await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    async fn finish_private_native(&self)->Result<(),crate::sequence_cleanup::Failure> {
        let settled=self.finish_private_settled_native().await?;
        crate::sequence_cleanup::Failure::combine("worker completed with failures",settled,false)
    }
    async fn finish_private_settled_native(&self)->Result<Vec<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure> {
        let _lane=self.lane.lock_async().await;
        if self.state.lock().closed {return Ok(Vec::new());}
        let mut settled=self.wait_locked_settled_native(false).await?;
        let producer=self.state.lock().producer.clone();
        if let Some(producer)=producer {
            let capabilities=producer.capabilities();
            let cap=capabilities.first().ok_or_else(||DataFlowError::Invalid(("private producer lacks participants").into()))?;
            let owner=serde_json::from_value(cap["owner"].clone()).map_err(|e|DataFlowError::Invalid((e.to_string()).into()))?;
            let request=cap["request"].as_u64().ok_or_else(||DataFlowError::Invalid(("private producer request absent").into()))?;
            let operation=cap["operation"].as_u64().ok_or_else(||DataFlowError::Invalid(("private producer operation absent").into()))?;
            let seal=self.client.call_async(json!({"method":"transfer","request":{"operation":"seal_native_producer",
                "owner":cap["owner"],"request":request,"producer_operation":operation,"pages":[],"indices":[],"retire_private":true}})).await;
            let mut already_retired=false;
            match seal {
                Ok(response)=> {
                    already_retired=response["retired"].as_bool().unwrap_or(false);
                }
                Err(e)=> {
                    if matches!(&e,DataFlowError::NotFound(_)|DataFlowError::Stale(_)) && self.private_receipt_retired_owned(cap,request,operation).await? {
                        settled.extend(self.wait_locked_settled_native(true).await?);
                        return Ok(settled);
                    }
                    // Another participant may already have sealed this producer
                    // and handed its pending plan to the executor. Until commit,
                    // a duplicate seal returns Busy. Join the exact operation
                    // below and require its zero-page receipt before retiring it.
                    if !matches!(&e,DataFlowError::Busy(_)) {return Err(e.into());}
                }
            }
            if already_retired {
                settled.extend(self.wait_locked_settled_native(true).await?);
                return Ok(settled);
            }
            loop {
                let response=match self.client.observe_operations_projection_async(owner,request,&[operation],true).await {
                    Ok(response)=>response,
                    Err(e)=>{
                        if matches!(&e,DataFlowError::NotFound(_)|DataFlowError::Stale(_)) && self.private_receipt_retired_owned(cap,request,operation).await? {
                            settled.extend(self.wait_locked_settled_native(true).await?);
                            return Ok(settled);
                        }
                        return Err(e.into());
                    },
                };
                let status=response["operations"].as_array().and_then(|rows|rows.iter().find(|row|row["operation"].as_u64()==Some(operation)))
                    .map(|row|&row["status"]);
                let Some(status)=status else {
                    if self.private_receipt_retired_owned(cap,request,operation).await? {
                        settled.extend(self.wait_locked_settled_native(true).await?);
                        return Ok(settled);
                    }
                    return Err((DataFlowError::Invalid(("private producer completion absent").into())).into());
                };
                match status["state"].as_str() {
                    Some("native_produced")=>{
                        if status["page_count"].as_u64()!=Some(0) {return Err((DataFlowError::Invalid(("private completion cannot retire published pages").into())).into());}
                        break;
                    },
                    Some("cancelled")=>{
                        return Err(DataFlowError::Cancelled.into());
                    },
                    Some("queued"|"running"|"waiting_dependencies"|"waiting_capacity"|"cancel_requested")=>{},
                    _=>return Err((DataFlowError::Invalid((format!("private producer drain failed: {status}")).into())).into()),
                }
            }
            self.client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
                "owner":cap["owner"],"request":request,"operations":[operation]}})).await?;
        }
        settled.extend(self.wait_locked_settled_native(true).await?);
        Ok(settled)
    }
    async fn private_receipt_retired(&self,cap:&Value,request:u64,operation:u64)->PyResult<bool> {
        self.private_receipt_retired_owned(cap,request,operation).await.map_err(error)
    }
    async fn private_receipt_retired_owned(&self,cap:&Value,request:u64,operation:u64)->omni_flow_data_flow_v2::types::Result<bool> {
        let proof=self.client.call_async(json!({"method":"transfer","request":{
            "operation":"private_native_producer_retired","owner":cap["owner"],
            "request":request,"producer_operation":operation}})).await?;
        Ok(proof["retired"].as_bool()==Some(true))
    }
    // Caller holds the native lane and has excluded further compute/staging.
    // Activation checkpoints and terminal completion share the physical fence.
    async fn drain_output_copies_locked(&self)->PyResult<Option<String>> {
        self.drain_output_copies_locked_outcome().await.0
            .map(|failure|failure.map(|failure|failure.diagnostic_owned())).map_err(CopyFailure::into_python)
    }
    async fn drain_output_copies_locked_owned(&self)->omni_flow_data_flow_v2::types::Result<Option<String>> {
        self.drain_output_copies_locked_outcome().await.0
            .map(|failure|failure.map(|failure|failure.diagnostic_owned())).map_err(CopyFailure::into_native)
    }
    async fn drain_output_copies_locked_outcome(&self)->(Result<Option<CopyFailure>,CopyFailure>,bool) {
        let copies={let mut state=self.state.lock();
            if state.output_copy_uncertain {
                let failure=state.output_copy_failed.clone().unwrap_or_else(||CopyFailure::from(DataFlowError::Quarantined("output copy fence unknown".into())));
                return (Err(failure),false);
            }
            state.output_copy_pending=true;
            std::mem::take(&mut state.output_copies)
        };
        let mut failures=Vec::new();let mut joined=true;
        for copy in copies {
            let (result,physical)=copy.run_outcome().await;joined &= physical;
            if let Err(error)=result {failures.push(error);}
        }
        let failure=CopyFailure::combine("native output copies failed",failures,false).err();
        let mut state=self.state.lock();
        state.output_copy_pending=false;
        state.output_copy_uncertain |= !joined;
        if failure.is_some() {state.output_copy_failed=failure;}
        if state.output_copy_uncertain {
            let failure=state.output_copy_failed.clone().unwrap_or_else(||CopyFailure::from(DataFlowError::Quarantined("output copy fence unknown".into())));
            return (Err(failure),false);
        }
        (Ok(state.output_copy_failed.clone()),true)
    }
    async fn observe_publications(&self,wait:bool)->PyResult<()> {
        self.observe_publications_native(wait).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    async fn observe_publications_native(&self,wait:bool)->Result<(),crate::sequence_cleanup::Failure> {
        self.observe_selected_publications_native(wait,None).await
    }
    async fn observe_activation_publications_native(&self,activation:&Arc<Activation>)->Result<(),crate::sequence_cleanup::Failure> {
        self.observe_selected_publications_native(true,Some(activation)).await
    }
    async fn observe_selected_publications_native(&self,wait:bool,activation:Option<&Arc<Activation>>)->Result<(),crate::sequence_cleanup::Failure> {
        let receipts=self.state.lock().publication_receipts.iter()
            .filter(|entry|activation.is_none_or(|expected|publication_in_activation(entry.activation.as_ref(),expected)))
            .map(|entry|(entry.operation,entry.receipt.clone())).collect::<Vec<_>>();
        self.observe_publication_receipts_native(wait,receipts).await
    }
    async fn observe_selected_publications_separated(&self,wait:bool,activation:Option<&Arc<Activation>>)->Result<Vec<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure> {
        let receipts=self.state.lock().publication_receipts.iter()
            .filter(|entry|activation.is_none_or(|expected|publication_in_activation(entry.activation.as_ref(),expected)))
            .map(|entry|(entry.operation,entry.receipt.clone())).collect::<Vec<_>>();
        self.observe_publication_receipts_separated(wait,receipts).await
    }
    async fn observe_publication_receipts_native(&self,wait:bool,receipts:Vec<(u64,PublicationReceipt)>)->Result<(),crate::sequence_cleanup::Failure> {
        let settled=self.observe_publication_receipts_separated(wait,receipts).await?;
        crate::sequence_cleanup::Failure::combine("worker publication completion failed",settled,false)
    }
    async fn observe_publication_receipts_separated(&self,wait:bool,receipts:Vec<(u64,PublicationReceipt)>)->Result<Vec<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure> {
        let mut unconfirmed=Vec::new();
        let mut settled=Vec::new();
        let mut completed=std::collections::HashSet::new();
        let mut drained=std::collections::HashSet::new();
        for (operation,receipt) in receipts {
            match receipt.observe(wait).await {
                Ok(Some(outcome))=>{
                    let mut physical_drained=outcome.physical_drained;
                    // A lost observation can be retried through the original MM
                    // ledger only after the captured compute fence has joined.
                    // The original failure remains visible after recovery.
                    if wait && !physical_drained && outcome.compute_drained {
                        let plan={let state=self.state.lock();
                            state.publication_receipts.iter().find(|entry|entry.operation==operation)
                                .map(|entry|(entry.physical_drained,entry.canonical.clone()))};
                        if let Some((already_drained,canonical))=plan {
                            if already_drained {physical_drained=true;} else {
                                let retry=async {
                                    let plan:omni_flow_data_flow_v2::sdk::publication::PublicationPlan=serde_json::from_str(&canonical)?;
                                    let child=omni_flow_data_flow_v2::sdk::frozen_child::FrozenChildDescriptor {
                                        owner:plan.owner,request:plan.request,allocation_operation:plan.allocation_operation,
                                        parent_operation:plan.parent_operation,child_operation:plan.producer_operation,
                                        participants:plan.ranks.iter().map(|rank|rank.participant).collect()};
                                    child.cancel_and_drain_unexported(&self.client).await
                                }.await;
                                match retry {Ok(())=>physical_drained=true,Err(failure)=>unconfirmed.push(failure.into())}
                            }
                        }
                    }
                    if physical_drained {drained.insert(operation);}
                    match outcome.result {
                        Ok(())=>{completed.insert(operation);},
                        Err(failure)=> {
                            if physical_drained && failure.is_settled_publication_failure() {
                                settled.push(failure);
                            } else {
                                unconfirmed.push(failure);
                            }
                        }
                    }
                },
                Ok(None) if wait=>unconfirmed.push(DataFlowError::Quarantined("publication completion absent".into()).into()),
                Ok(None)=>(),
                Err(error)=>unconfirmed.push(DataFlowError::Quarantined(format!("publication receipt unconfirmed: {error}")).into()),
            }
        }
        // Retain logical failures for every observer, including repeated close.
        // Physical completion is independent evidence from the same receipt.
        if !drained.is_empty() || !completed.is_empty() {
            self.state.lock().publication_receipts.retain_mut(|entry| {
                if drained.contains(&entry.operation) {entry.physical_drained=true;}
                if !completed.contains(&entry.operation) {return true;}
                entry.observed=true;
                entry.publication_context.is_some()
            });
        }
        if !unconfirmed.is_empty() {
            unconfirmed.extend(settled);
            return Err(crate::sequence_cleanup::Failure::combine("worker publication completion failed",unconfirmed,false).unwrap_err());
        }
        Ok(settled)
    }
    async fn wait_locked(&self,close:bool)->PyResult<()> {
        self.wait_locked_native(close).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    async fn wait_locked_native(&self,close:bool)->Result<(),crate::sequence_cleanup::Failure> {
        let settled=self.wait_locked_settled_native(close).await?;
        crate::sequence_cleanup::Failure::combine("worker completed with failures",settled,false)
    }
    async fn wait_locked_settled_native(&self,close:bool)->Result<Vec<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure> {
        let closed={let mut state=self.state.lock();if !state.closed {state.recording=true;}state.closed};
        if closed {
            return self.observe_selected_publications_separated(true,None).await;
        }
        // Logical failure is preserved after cleanup; only an unconfirmed
        // physical receipt prevents the original grants from retiring.
        let publication=self.observe_selected_publications_separated(true,None).await;
        let (copies,physical)=self.drain_output_copies_locked_outcome().await;
        let (settled_publications,publication_failure)=match publication {
            Ok(settled)=>(settled,None),
            Err(failure)=>(Vec::new(),Some(failure)),
        };
        let publication_drained=self.state.lock().publication_receipts.iter().all(|entry|entry.physical_drained);
        let mut failures=Vec::new();
        let copy_failure=match copies {
            Ok(failure)=>failure,
            Err(failure)=>{failures.push(failure);None},
        };
        if !physical || !publication_drained {
            failures.extend(publication_failure);
            failures.extend(settled_publications);
            if failures.is_empty() {failures.push(DataFlowError::Quarantined("worker output copy fence unconfirmed".into()).into());}
            return crate::sequence_cleanup::Failure::combine("worker output copy remains unknown",failures,false).map(|()|unreachable!());
        }
        if let Some(failure)=publication_failure {failures.push(failure);}
        if !failures.is_empty() {return crate::sequence_cleanup::Failure::combine("worker publication remains unconfirmed",failures,false).map(|()|unreachable!());}
        {
            let pending_grants = {
                let state = self.state.lock();
                if state.recorded && !self.host && state.recorded_grants < state.grants.len() {
                    Some((state.stream.unwrap_or(0), state.recorded_grants, state.grants[state.recorded_grants..].to_vec()))
                } else {
                    None
                }
            };
            if let Some((stream, start_idx, to_record)) = pending_grants {
                let mut advanced = start_idx;
                for grant in &to_record {
                    match grant.record_owned(stream) {
                        Ok(()) => { advanced += 1; }
                        Err(DataFlowError::Busy(_)) => {
                            if let Err(err) = grant.wait_checkpoint_owned(false).await {
                                failures.push(err.into());
                                break;
                            }
                            if let Err(err) = grant.record_owned(stream) {
                                failures.push(err.into());
                                break;
                            }
                            advanced += 1;
                        }
                        Err(error) => { failures.push(error.into()); break; }
                    }
                }
                self.state.lock().recorded_grants = advanced;
            }
        }
        let (grants,lease,recorded,stream)={let state=self.state.lock();
            if state.closed {return Ok(settled_publications);}
            (state.grants.clone(),state.lease.clone(),state.recorded,state.stream)
        };
        if !recorded && stream.is_some() {
            failures.push(DataFlowError::Quarantined("record actual compute stream before closing worker guard".into()).into());
        }
        for grant in grants {
            let result=if recorded {grant.complete_recorded_owned(self.host).await}
                else {grant.retire_retained_owned(self.host,0).await};
            if let Err(error)=result {failures.push(error.into());}
        }
        if close {
            let (children,sources)={let state=self.state.lock();(state.frozen_children.clone(),state.frozen_sources.clone())};
            let children=crate::frozen_child::FrozenChildren {children,client:self.client.clone()};
            let drains=omni_native_runtime::task::collect_bounded((0..2).map(|index| {
                let children=&children;let sources=&sources;
                async move {
                    if index==0 {children.drain_owned().await}
                    else {omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource::drain_all_async(sources)
                        .await.map(|_|()).map_err(crate::sequence_cleanup::Failure::from)}
                }
            }),std::num::NonZeroUsize::new(2).unwrap()).await;
            failures.extend(drains.into_iter().filter_map(Result::err));
            crate::sequence_cleanup::Failure::combine("worker physical drain failed",failures,false)?;
            if let Some(lease)=lease {lease.close_owned().await?;}
            let (rank,mounted,wake_activation)={
                let mut state=self.state.lock();
                state.closed=true;
                (state.rank,state.request_mount.is_some(),state.activation.clone())
            };
            if let Some(activation)=wake_activation {
                activation.changed.notify_waiters();
            }
            self.mount_changed.notify_waiters();
            let removed=if let Some(registry)=self.registry.upgrade() {
                let mut workers=registry.workers.lock();let key=(self.ticket.clone(),rank);
                if !mounted && workers.get(&key).is_some_and(|guard|std::ptr::eq(Arc::as_ptr(&guard.inner),self)) {workers.remove(&key)}else{None}
            }else{None};
            drop(removed);
        } else {
            crate::sequence_cleanup::Failure::combine("worker physical checkpoint failed",failures,false)?;
        }
        if let Some(copy_failure)=copy_failure {
            let mut all=settled_publications;
            all.push(copy_failure);
            return crate::sequence_cleanup::Failure::combine("worker completed with failures",all,false).map(|()|unreachable!());
        }
        Ok(settled_publications)
    }
}
#[pymethods]
impl WorkerGuard {
    /// Bind immutable descriptors issued by the original master, once per writer.
    fn bind_completion_templates(&self,py:Python<'_>,first:usize,templates:String)->PyResult<()> {
        py.without_gil(||self.bind_completion_templates_native(first,templates))
    }

    fn completion_plan(&self,py:Python<'_>,first:usize,stop:usize)->PyResult<(String,String,Vec<u32>)> {
        py.without_gil(|| self.completion_plan_native(first,stop))
    }
    /// Stage snapshots into already admitted storage. Source tensors remain
    /// immutable until wait_checkpoint or terminal completion drains copies.
    /// Staging excludes further compute; it does not freeze data at submission.
    /// Activation reuse is allowed only after the checkpoint physically joins.
    #[pyo3(signature=(destination,bindings))]
    fn stage_output_copies(&self,py:Python<'_>,destination:Py<NativeGrant>,bindings:Vec<crate::grant::TensorCopyBinding>)->PyResult<()> {
        py.without_gil(||self.check_output_capture_native())?;
        let copy=crate::grant::PreparedTensorCopy::capture(py,destination.borrow(py).clone(),bindings)?;
        py.without_gil(||self.append_output_capture_native(copy))
    }
    /// Complete an interval capture without retiring the live source writer.
    /// The owned future keeps reservations alive after observer cancellation.
    /// No next forward may bind until the physical copies have drained.
    fn flush_output_copies_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let owner = self.inner.clone();
        let reserve = self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py, event_loop, port,
            async move {owner.flush_output_copies().await}, |(), py| Ok(py.None()),
            |error: PyErr| error, move || reserve.reserve_output_flush())
    }
    fn join_output_copies(&self,py:Python<'_>)->PyResult<()> {
        py.without_gil(|| {
            self.inner.reserve_output_flush()?;
            omni_native_runtime::task::block_on(self.inner.flush_output_copies())
        })
    }
    // Synchronous compute loops submit native work without an asyncio owner
    // loop. The shared owned-Future bridge retains physical work even when its
    // observer is dropped/cancelled; callers inspect completion without waits.
    #[pyo3(signature=(workspace_bindings=Vec::new()))]
    fn submit_prepare(&self, py: Python<'_>,workspace_bindings:Vec<crate::retained_forward::WorkspaceBinding>) -> PyResult<Py<PyAny>> {
        py.without_gil(||self.register_accepted_owned()).map_err(error)?;
        let owner = self.inner.clone();
        let registry=owner.registry.upgrade().ok_or_else(||PyRuntimeError::new_err("worker registry closed"))?;
        let preparations=py.without_gil(||crate::retained_forward::reserve_workspaces(&registry,&owner.client,&owner.completions,workspace_bindings))?;
        omni_native_runtime::bindings::future::owned_future_to_python(
            py, owner.prepare_with_workspaces(preparations), |(), py| Ok(py.None()), |e: PyErr| e)
    }
    #[getter]
    fn publication_delegate(&self)->PyResult<bool> {
        self.publication_delegate_native()
    }
    #[getter]
    fn publication_group_json(&self,py:Python<'_>)->PyResult<String> {
        py.without_gil(|| {
            let state=self.inner.state.lock();
            if !state.ready || state.closed {return Err(PyRuntimeError::new_err("publication group requires active original writer"));}
            let declared=match state.producer.as_ref() {
                Some(Producer::Kv(value))=>value.inner.publication_delegate,
                None=>serde_json::from_str::<Value>(&self.inner.ticket)
                    .map_err(|error|PyValueError::new_err(error.to_string()))?
                    .get("publication_delegate").and_then(Value::as_u64)
                    .and_then(|rank|u32::try_from(rank).ok()),
            }.ok_or_else(||PyValueError::new_err("original writer has no publication delegate declaration"))?;
            let group=omni_flow_data_flow_v2::sdk::frozen_child::PublicationGroupDescriptor::from_capabilities(&self.inner.capabilities,declared).map_err(error)?;
            if !group.participants.iter().any(|participant|participant.rank==state.rank) {
                return Err(PyValueError::new_err("worker rank absent from original publication group"));
            }
            serde_json::to_string(&group).map_err(|error|PyValueError::new_err(error.to_string()))
        })
    }
    fn submit_prepare_frozen_child(&self,py:Python<'_>,slots:Vec<u32>,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            owner.prepare_frozen_child_locked(slots,serving_request,epoch).await
        },|child,py|Ok(Py::new(py,child)?.into_any()),|error:PyErr|error)
    }
    fn submit_prepare_frozen_children(&self,py:Python<'_>,slots:Vec<u32>,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        self.submit_prepare_pd_children(py,Vec::new(),slots,serving_request,epoch)
    }
    fn submit_prepare_pd_children(&self,py:Python<'_>,read_positions:Vec<usize>,slots:Vec<u32>,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        if slots.is_empty() || slots.len()>65536 || slots.iter().collect::<std::collections::BTreeSet<_>>().len()!=slots.len() {
            return Err(PyValueError::new_err("frozen children require 1..65536 unique writable positions"));
        }
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            // Reject an unsupported/missing prefix owner before admitting any
            // publication children. A metadata precondition must not strand a
            // partially created collection awaiting unattached worker events.
            let prefix_parent=if read_positions.is_empty() {None} else {
                match owner.state.lock().producer.clone() {
                    Some(Producer::Kv(parent))=>Some(parent),
                    None=>return Err(PyRuntimeError::new_err("retained child parent absent")),
                }
            };
            let mut collection=crate::frozen_child::FrozenChildren {children:Vec::new(),client:owner.client.clone()};
            for chunk in slots.chunks(256) {match owner.prepare_frozen_child_locked(chunk.to_vec(),serving_request,epoch).await {
                Ok(child)=>collection.children.push(child),
                Err(failure)=>return match collection.cancel_and_drain().await {
                    Ok(())=>Err(failure),Err(cleanup)=>Err(PyRuntimeError::new_err(format!("{failure}; partial child prepare drain unconfirmed: {cleanup}")))
                },
            }}
            if let Some(parent)=prefix_parent {
                let retained=parent.inner.prepare_retained_source_async(read_positions,serving_request,epoch,false).await.map_err(error);
                match retained {
                    Ok(source)=>collection.children[0].retain_prefix(source).await?,
                    Err(failure)=>return match collection.cancel_and_drain().await {
                        Ok(())=>Err(failure),Err(cleanup)=>Err(PyRuntimeError::new_err(format!("{failure}; retained child drain unconfirmed: {cleanup}")))
                    },
                }
            }
            Ok(collection)
        },|children,py|Ok(Py::new(py,children)?.into_any()),|error:PyErr|error)
    }
    fn submit_complete_frozen_child(&self,py:Python<'_>,descriptor_json:String)->PyResult<Py<PyAny>> {
        let descriptor=serde_json::from_str(&descriptor_json).map_err(|error|PyValueError::new_err(error.to_string()))?;
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            owner.complete_frozen_child_locked(descriptor).await
        },|(),py|Ok(py.None()),|error:PyErr|error)
    }
    fn submit_complete_frozen_children(&self,py:Python<'_>,descriptor_json:String)->PyResult<Py<PyAny>> {
        let descriptor:omni_flow_data_flow_v2::sdk::frozen_child::FrozenChildrenDescriptor=serde_json::from_str(&descriptor_json)
            .map_err(|error|PyValueError::new_err(error.to_string()))?;
        descriptor.check().map_err(error)?;
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            let mut failures=Vec::new();
            for child in descriptor.children {if let Err(error)=owner.complete_frozen_child_locked(child).await {failures.push(error.to_string());}}
            if failures.is_empty(){Ok(())}else{Err(PyRuntimeError::new_err(failures.join("; ")))}
        },|(),py|Ok(py.None()),|error:PyErr|error)
    }
    fn submit_prepare_retained_source(&self,py:Python<'_>,positions:Vec<usize>,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            owner.prepare_retained_source_native(positions,serving_request,epoch).await
        },|source,py|Ok(Py::new(py,source)?.into_any()),|e:PyErr|e)
    }

    fn submit_prepare_frozen_source(&self,py:Python<'_>,slots:Vec<u32>,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            owner.prepare_frozen_source_native(slots,serving_request,epoch).await
        },|source,py|Ok(Py::new(py,source)?.into_any()),|e:PyErr|e)
    }

    /// Join immutable prefix and newly completed suffix in the original native
    /// observer. No Python composite future or second completion authority.
    fn submit_prepare_pd_source(&self,py:Python<'_>,read_positions:Vec<usize>,write_slots:Vec<u32>,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        if read_positions.is_empty() && write_slots.is_empty() {return Err(PyValueError::new_err("PD source coverage is empty"));}
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            let mut sources=Vec::new();
            if !read_positions.is_empty() {sources.extend(owner.prepare_retained_source_native(read_positions,serving_request,epoch).await?.inner);}
            if !write_slots.is_empty() {
                match owner.prepare_frozen_source_native(write_slots,serving_request,epoch).await {
                    Ok(source)=>sources.extend(source.inner),
                    Err(failure)=>{
                        if let Err(cleanup)=omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource::cancel_and_drain_all_async(&sources).await {
                            return Err(error(DataFlowError::Quarantined(format!("{failure}; retained prefix drain unconfirmed: {cleanup}"))));
                        }
                        return Err(failure);
                    },
                }
            }
            Ok(crate::frozen_source::FrozenSource {inner:sources})
        },|source,py|Ok(Py::new(py,source)?.into_any()),|e:PyErr|e)
    }
    fn submit_landing(&self,py:Python<'_>,metadata_json:String,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        let inputs:Vec<omni_flow_data_flow_v2::sdk::landing::LandingInput>=serde_json::from_str(&metadata_json)
            .map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            let (lease,producer)={let state=owner.state.lock();
                if !state.ready || state.closed || state.recorded || state.recording {
                    return Err(PyRuntimeError::new_err("landing requires an active prepared writer"));
                }
                (state.lease.clone().ok_or_else(||PyRuntimeError::new_err("landing requires publication owner"))?,
                 state.producer.clone().ok_or_else(||PyRuntimeError::new_err("landing producer absent"))?)
            };
            match (lease,producer) {
                (HeldLease::Kv(lease),Producer::Kv(producer))=>lease.land_into_async(&producer.inner,inputs,serving_request,epoch).await.map_err(error)?,
            };
            Ok(())
        },|(),py|Ok(py.None()),|e:PyErr|e)
    }
    fn submit_frozen_landing(&self,py:Python<'_>,metadata_json:String,serving_request:u64,epoch:u64)->PyResult<Py<PyAny>> {
        let inputs:omni_flow_data_flow_v2::sdk::landing::FrozenLandingInput=serde_json::from_str(&metadata_json)
            .map_err(|e|PyValueError::new_err(e.to_string()))?;
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            let _lane=owner.lane.lock_async().await;
            let (lease,producer)={let state=owner.state.lock();
                if !state.ready || state.closed || state.recorded || state.recording {
                    return Err(PyRuntimeError::new_err("landing requires an active prepared writer"));
                }
                (state.lease.clone().ok_or_else(||PyRuntimeError::new_err("landing requires publication owner"))?,
                 state.producer.clone().ok_or_else(||PyRuntimeError::new_err("landing producer absent"))?)
            };
            match (lease,producer) {
                (HeldLease::Kv(lease),Producer::Kv(producer))=>lease.land_frozen_into_async(&producer.inner,inputs,serving_request,epoch).await.map_err(error)?,
            };
            Ok(())
        },|(),py|Ok(py.None()),|e:PyErr|e)
    }
    /// Capture this compute boundary, retain the physical obligation with the
    /// original worker, then let the shared Rust runtime admit/attach/complete.
    /// completion_stream is the caller's explicit joined calculation boundary,
    /// including this writer and any collaborating compute streams. The bound
    /// writer stream is not a substitute for that boundary.
    #[pyo3(signature=(descriptor,completion_stream))]
    fn submit_publication_completion(&self,py:Python<'_>,descriptor:String,completion_stream:Option<u64>)->PyResult<()> {
        py.without_gil(|| self.submit_publication_completion_native(&descriptor,completion_stream))
    }
    fn submit_wait_completion(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let owner = self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(
            py, async move { owner.wait(false).await }, |(), py| Ok(py.None()), |e: PyErr| e)
    }
    fn submit_finish_private(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(
            py,async move {owner.finish_private_and_close().await},|(),py|Ok(py.None()),|e:PyErr|e)
    }
    fn finish_private_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.finish_private_and_close().await},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    fn submit_close(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let owner = self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(
            py, async move { owner.wait(true).await }, |(), py| Ok(py.None()), |e: PyErr| e)
    }
    fn submit_cancel_request(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // Signal only the request authenticated by this prepared producer.
        // This neither cancels the serving controller nor proves retirement.
        let owner=self.inner.clone();
        let capabilities={let state=owner.state.lock();
            if !state.ready || state.closed {return Err(PyRuntimeError::new_err("cancel requires a live prepared worker guard"));}
            state.producer.as_ref().ok_or_else(||PyRuntimeError::new_err("prepared worker producer absent"))?.capabilities()
        };
        let first=capabilities.first().ok_or_else(||PyRuntimeError::new_err("prepared worker capabilities absent"))?;
        let original_owner:omni_flow_data_flow_v2::lifecycle::OwnerToken=serde_json::from_value(first["owner"].clone())
            .map_err(|e|PyValueError::new_err(e.to_string()))?;
        let request=first["request"].as_u64().ok_or_else(||PyValueError::new_err("prepared worker request absent"))?;
        if capabilities.iter().any(|cap|cap["owner"]!=first["owner"] || cap["request"]!=first["request"]) {
            return Err(PyValueError::new_err("worker producer spans different request owners"));
        }
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            owner.client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request",
                "owner":original_owner,"request":request}})).await.map(|_|())
        },|(),py|Ok(py.None()),error)
    }
    #[pyo3(signature=(event_loop,port,workspace_bindings=Vec::new()))]
    fn prepare_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        workspace_bindings:Vec<crate::retained_forward::WorkspaceBinding>)->PyResult<Py<PyAny>> {
        py.without_gil(||self.register_accepted_owned()).map_err(error)?;
        let owner=self.inner.clone();
        let registry = owner.registry.upgrade().ok_or_else(|| PyRuntimeError::new_err("worker registry closed"))?;
        let preparations=py.without_gil(||crate::retained_forward::reserve_workspaces(&registry,&owner.client,&owner.completions,workspace_bindings))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            owner.prepare_with_workspaces(preparations),|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }

    fn drain_writer_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,close:bool)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.drain_writer(close).await},|_,py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {owner.wait(true).await},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    fn wait_completion_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.inner.clone();omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {owner.wait(false).await},|(),py|Ok(py.None()),|e:PyErr|e,||Ok(()))
    }
    #[getter]
    fn cursor(&self, py: Python<'_>) -> Option<usize> {
        py.without_gil(|| self.inner.state.lock().cursor)
    }
    fn bind_span(&self, py: Python<'_>, first: usize, page_size: usize, slots: Vec<u32>) -> PyResult<()> {
        py.without_gil(||self.bind_span_native(first,page_size,slots))
    }
    /// Non-token resources retain their physical group; their accepted cursor
    /// is a sequence position, never a multiplication of state slots by pages.
    fn bind_resource_group(&self,py:Python<'_>,group_id:String)->PyResult<()> {
        py.without_gil(||self.bind_resource_group_native(group_id))
    }
    fn begin_activation(&self, py: Python<'_>, start: usize) -> PyResult<WorkerActivation> {
        py.without_gil(||self.begin_activation_native(start))
    }
    /// The registry stores this original owner, not another producer or grant.
    /// It survives destruction of a terminal engine Req until final close.
    fn retain(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(||self.retain_native())
    }
    /// Prepare reusable local GPU events once, while the request writer is idle.
    /// This does not create another grant or change the MM ownership authority.
    fn prepare_checkpoints(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(||self.prepare_checkpoints_native())
    }
    /// Fence an activation without completing the session's original grants.
    /// The caller records on its actual compute thread and awaits before reuse.
    #[pyo3(signature=(end,stream=None))]
    fn record_checkpoint(&self, py: Python<'_>, end: usize, stream: Option<u64>) -> PyResult<()> {
        let activation=py.without_gil(|| {
            let state=self.inner.state.lock();
            if !state.ready || !state.checkpoint_ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                return Err(PyRuntimeError::new_err("checkpoint requires a prepared live writer"));
            }
            state.activation.clone().ok_or_else(||PyRuntimeError::new_err("writer activation has not begun"))
        })?;
        py.without_gil(||self.inner.record_activation_checkpoint(&activation,end,stream))
    }

    fn wait_checkpoint_async(&self, py: Python<'_>, event_loop: Py<PyAny>, port: &omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        // Capture the invocation's original activation before accepting the
        // Future, rather than observing whichever activation runs later.
        let activation=py.without_gil(||self.inner.state.lock().activation.clone())
            .ok_or_else(||PyRuntimeError::new_err("writer has no activation checkpoint"))?;
        WorkerActivation {owner:self.inner.clone(),activation}.wait_checkpoint_async(py,event_loop,port)
    }
    /// Join the original activation and all accepted publications while
    /// retaining its reusable grants. Capture before scheduling so an old
    /// terminal cannot silently wait on a later activation.
    fn quiesce_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let future=py.without_gil(||self.quiescence_owned()).map_err(error)?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,future,
            |(),py|Ok(py.None()),crate::sequence_cleanup::Failure::into_python,||Ok(()))
    }
    #[getter] fn publication(&self,py:Python<'_>)->PyResult<PreparedPublication> {
        let handle=PreparedPublication {inner:self.inner.clone()};handle.lease(py)?;Ok(handle)
    }
    #[getter] fn producer(&self,py:Python<'_>)->PyResult<Option<Py<PyAny>>> {py.without_gil(||self.inner.state.lock().producer.clone()).map(|p|p.into_python(py)).transpose()}
    #[getter] fn grants(&self,py:Python<'_>)->Vec<NativeGrant> {py.without_gil(||self.inner.state.lock().grants.clone())}
    #[getter] fn participant_rank(&self,py:Python<'_>)->u32 {py.without_gil(||self.inner.state.lock().rank)}
    #[getter] fn slots(&self,py:Python<'_>)->Vec<u32> {py.without_gil(||self.inner.state.lock().slots.clone())}
    /// Physical placement is readable only from a live, authorized worker.
    /// History writers resolve rank-local slots from the already imported
    /// authority/ticket, without requiring a retained activation bind_span.
    /// This is a local descriptor query, not another allocation or IO wait.
    #[getter]
    fn prepared_slots(&self,py:Python<'_>)->PyResult<Vec<u32>> {
        py.without_gil(|| {
            let state=self.inner.state.lock();
            if !state.ready || state.closed || state.recording || state.recorded || state.checkpoint_pending {
                return Err(PyRuntimeError::new_err("worker guard is not ready for placement"));
            }
            let Some(HeldLease::Kv(lease))=state.lease.as_ref() else {return Err(PyRuntimeError::new_err("worker KV lease absent"));};
            lease.local_binding_for_pools(&self.inner.pools).map(|(_,slots)|slots).map_err(error)
        })
    }
    #[getter]
    fn prepared_component_slots(&self,py:Python<'_>)->PyResult<String> {
        py.without_gil(|| {
            let mut state=self.inner.state.lock();
            if !state.ready || state.closed || state.recording || state.recorded || state.checkpoint_pending {
                return Err(PyRuntimeError::new_err("worker guard is not ready for placement"));
            }
            // Geometry belongs to the original allocation receipt, not the
            // activation cursor. Retain only its projection with this owner.
            check_kv_component_lease(&state).map_err(error)?;
            if let Some(rows)=&mut state.component_slots {
                return rows.wire().map_err(|e|PyValueError::new_err(e.to_string()));
            }
            let Some(HeldLease::Kv(lease))=state.lease.as_ref() else {return Err(PyRuntimeError::new_err("worker KV lease absent"));};
            let rows=lease.local_component_bindings(&self.inner.pools).map_err(error)?;
            let rows=component_slots_wire(rows).map_err(|e|PyValueError::new_err(e.to_string()))?;
            state.component_slots=Some(ComponentSlots::Wire(rows.clone()));
            Ok(rows)
        })
    }
    /// Reuse immutable allocation geometry, never the authorization check.
    fn component_placements(&self, py: Python<'_>, pools: Vec<String>, rank: u32) -> PyResult<Py<PyTuple>> {
        py.without_gil(|| {
            let state = self.inner.state.lock();
            if !state.ready || state.closed || state.recording || state.recorded || state.checkpoint_pending {
                return Err(PyRuntimeError::new_err("worker guard is not ready for placement"));
            }
            if rank != state.rank || pools.len() != self.inner.pools.len()
                || pools.iter().collect::<std::collections::HashSet<_>>().len() != pools.len()
                || pools.iter().any(|pool| pool.is_empty() || !self.inner.pools.contains(pool)) {
                return Err(PyValueError::new_err("component placement pools or rank differ from worker registration"));
            }
            check_kv_component_lease(&state).map_err(error)?;
            Ok(())
        })?;
        let rows = self.inner.component_placements.get_or_try_init(py, || {
            let receipt=py.without_gil(|| {
                let state=self.inner.state.lock();
                if !state.ready || state.closed || state.recording || state.recorded || state.checkpoint_pending {
                    return Err(PyRuntimeError::new_err("worker guard is not ready for placement"));
                }
                check_kv_component_lease(&state).map_err(error)?;
                let receipt=state.component_slots.as_ref().and_then(ComponentSlots::receipt)
                    .ok_or_else(||PyRuntimeError::new_err("prepared KV component projection absent"))?;
                drop(state);
                receipt.validate(&self.inner.pools,rank).map_err(error)
            })?;
            // No native mutex is held while allocating or dropping Python refs.
            receipt.into_python(py)
        })?;
        Ok(rows.clone_ref(py))
    }
    /// Local descriptor of the actual compute stream, for staged state copies.
    /// No synchronization or ownership transfer; the guard must still be active.
    #[getter]
    fn compute_stream(&self, py: Python<'_>) -> PyResult<Option<u64>> {
        py.without_gil(|| {
            let state = self.inner.state.lock();
            if !state.ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                return Err(PyRuntimeError::new_err("compute stream requires an active worker"));
            }
            if self.inner.host { return Ok(None); }
            state.stream.map(Some).ok_or_else(|| PyRuntimeError::new_err("worker has no bound compute stream"))
        })
    }
    #[getter]
    fn recorded(&self, py: Python<'_>) -> bool {
        omni_native_runtime::bindings::python::with_native_state(&self.inner.state, py, |s| s.recorded)
    }
    #[pyo3(signature=(stream=None))]
    fn bind_stream(&self, py: Python<'_>, stream: Option<u64>) -> PyResult<()> {
        let result = omni_native_runtime::bindings::python::with_native_state(
            &self.inner.state, py, |s| bind_stream_state(s, stream));
        // Construct Python errors only after the native state guard is dropped.
        result.map_err(BindStreamError::into_python)
    }
    #[pyo3(signature=(stream=None))]
    fn record_completion(&self,py:Python<'_>,stream:Option<u64>)->PyResult<()> {py.without_gil(||{let mut s=self.inner.state.lock();if s.recorded{return Ok(());}let stream=stream.or(s.stream).unwrap_or(0);if s.stream.is_some_and(|bound|bound!=stream) {return Err(PyValueError::new_err("completion stream differs from prepared compute stream"));}s.recording=true;if !self.inner.host {s.stream=Some(stream);}if !self.inner.host && s.output_copies.is_empty() && !s.output_copy_pending {while s.recorded_grants<s.grants.len() {s.grants[s.recorded_grants].record_native(stream)?;s.recorded_grants+=1;}}s.recorded=true;Ok(())})}
    /// Record CUDA stream completion and immediately hand the recorded grants to
    /// the bounded native completion worker so the MM receives its `D` ACK as
    /// soon as the GPU event completes instead of waiting for deferred worker
    /// release. Still requires explicit `submit_wait_completion`/`submit_close`
    /// to observe any backend error and retire the guard cleanly.
    #[pyo3(signature=(stream=None))]
    fn record_completion_async(&self, py: Python<'_>, stream: Option<u64>) -> PyResult<()> {
        py.without_gil(|| {
            let grants_to_submit = {
                let mut s = self.inner.state.lock();
                if s.recorded {
                    return Ok(());
                }
                let stream = stream.or(s.stream).unwrap_or(0);
                if s.stream.is_some_and(|bound| bound != stream) {
                    return Err(PyValueError::new_err("completion stream differs from prepared compute stream"));
                }
                s.recording = true;
                if !self.inner.host {
                    s.stream = Some(stream);
                }
                let mut recorded_now = Vec::new();
                if !self.inner.host && s.output_copies.is_empty() && !s.output_copy_pending {
                    while s.recorded_grants < s.grants.len() {
                        s.grants[s.recorded_grants].record_native(stream)?;
                        recorded_now.push(s.grants[s.recorded_grants].clone());
                        s.recorded_grants += 1;
                    }
                }
                s.recorded = true;
                recorded_now
            };
            for grant in grants_to_submit {
                grant.submit_recorded_completion()?;
            }
            Ok(())
        })
    }
    fn poll(&self,py:Python<'_>)->PyResult<bool> {py.without_gil(||{let s=self.inner.state.lock();if s.closed{return Ok(true);}if let Some(error)=&s.output_copy_failed{return Err(PyRuntimeError::new_err(error.diagnostic_owned()));}if !s.recorded || s.output_copy_pending || !s.output_copies.is_empty() || s.recorded_grants<s.grants.len() && !self.inner.host{return Ok(false);}let mut ready=true;for grant in &s.grants {ready &= grant.poll_native()?;}Ok(ready)})}
}

impl Client {
    pub(crate) fn held_forward_worker_impl(&self, ticket: String, rank: u32) -> PyResult<Option<WorkerGuard>> {
        self.inner.owner().map_err(error)?;
        let guard=self.retained_forwards.workers.lock().get(&(ticket, rank)).cloned();
        Ok(guard.filter(|guard|guard.inner.held.load(Ordering::Acquire)))
    }
}

impl WorkerOwner {
    async fn wait_activation_checkpoint(&self,activation:&Arc<Activation>)->PyResult<()> {
        self.wait_activation_checkpoint_owned(activation).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    async fn wait_activation_checkpoint_owned(&self,activation:&Arc<Activation>)->Result<(),crate::sequence_cleanup::Failure> {
        let settled=self.wait_activation_checkpoint_settled_owned(activation).await?;
        if !settled.is_empty() {
            self.state.lock().checkpoint_failed=true;
            activation.changed.notify_waiters();
            return crate::sequence_cleanup::Failure::combine("activation checkpoint failed",settled,false);
        }
        Ok(())
    }
    async fn wait_activation_checkpoint_settled_owned(&self,activation:&Arc<Activation>)->Result<Vec<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure> {
        if activation.completed.load(Ordering::Acquire) {return Ok(Vec::new());}
        let _lane=self.lane.lock_async().await;
        if activation.completed.load(Ordering::Acquire) {return Ok(Vec::new());}
        let grants={let state=self.state.lock();
            if state.closed && !state.checkpoint_failed && state.activation.as_ref().is_some_and(|current|Arc::ptr_eq(current,activation)) {
                activation.completed.store(true, Ordering::Release);
                return Ok(Vec::new());
            }
            if !state.activation.as_ref().is_some_and(|current|Arc::ptr_eq(current,activation))
                || state.closed || state.checkpoint_failed || !state.checkpoint_pending
            {return Err(DataFlowError::Busy("writer has no pending activation checkpoint".into()).into());}
            state.grants.clone()
        };
        let publication=self.observe_selected_publications_separated(false,None).await;
        let (copies,physical)=self.drain_output_copies_locked_outcome().await;
        let (settled_publications,mut failures)=match publication {
            Ok(settled)=>(settled,Vec::new()),
            Err(failure)=>(Vec::new(),vec![failure]),
        };
        match copies {Ok(Some(failure))|Err(failure)=>failures.push(failure),Ok(None)=>()};
        if !physical {
            if failures.is_empty() {failures.push(DataFlowError::Quarantined("activation output copy fence unknown".into()).into());}
        } else {
            for grant in grants {
                if let Err(error)=grant.wait_checkpoint_owned(self.host).await {failures.push(error.into());}
            }
        }
        if !failures.is_empty() {
            {
                self.state.lock().checkpoint_failed=true;
            }
            activation.changed.notify_waiters();
            return crate::sequence_cleanup::Failure::combine("activation checkpoint failed",failures,false).map(|()|unreachable!());
        }
        {
            let mut state=self.state.lock();
            state.cursor=state.checkpoint_end.take();state.activation_start=None;state.checkpoint_pending=false;
            activation.completed.store(true,Ordering::Release);
        }
        activation.changed.notify_waiters();
        Ok(settled_publications)
    }
    async fn wait_activation_quiesce_owned(
        &self,
        activation: &Arc<Activation>,
        require_unmounted: bool,
    ) -> Result<(), crate::sequence_cleanup::Failure> {
        loop {
            let mut notified = Box::pin(activation.changed.notified());
            notified.as_mut().enable();
            let needs_wait = {
                let state = self.state.lock();
                if !state.activation.as_ref().is_some_and(|current| Arc::ptr_eq(current, activation))
                    || state.checkpoint_failed
                    || state.closed
                {
                    false
                } else if activation.completed.load(Ordering::Acquire) {
                    false
                } else {
                    !state.checkpoint_pending && state.request_mount.is_some()
                }
            };
            if !needs_wait {
                break;
            }
            notified.await;
        }
        self.wait_activation_checkpoint_owned(activation).await?;
        if require_unmounted {
            loop {
                let mut notified = Box::pin(activation.changed.notified());
                notified.as_mut().enable();
                let mounted = {
                    let state = self.state.lock();
                    state.activation.as_ref().is_some_and(|current| Arc::ptr_eq(current, activation))
                        && !state.closed
                        && !state.checkpoint_failed
                        && state.request_mount.is_some()
                };
                if !mounted {
                    break;
                }
                notified.await;
            }
        }
        Ok(())
    }
    async fn prepare_frozen_child_locked(&self,slots:Vec<u32>,serving_request:u64,epoch:u64)->PyResult<crate::frozen_child::FrozenChild> {
            let (lease,parent,rank)={let state=self.state.lock();
                if !state.ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                    return Err(PyRuntimeError::new_err("child preparation requires an active original writer"));
                }
                (state.lease.clone().ok_or_else(||PyRuntimeError::new_err("child preparation requires original publication owner"))?,
                 state.producer.clone().ok_or_else(||PyRuntimeError::new_err("child preparation requires original parent producer"))?,state.rank)
            };
            if slots.is_empty() || slots.len()>256 || slots.iter().collect::<std::collections::BTreeSet<_>>().len()!=slots.len() {
                return Err(PyValueError::new_err("one frozen child requires 1..256 unique writable positions"));
            }
            let Producer::Kv(p)=&parent;
            let parent_operation=p.inner.operation;
            let parent_caps=parent.capabilities();
            let capability=parent_caps.first().ok_or_else(||PyValueError::new_err("original writer capabilities absent"))?;
            // Re-read the original daemon-owned declaration. A modified ticket
            // cannot give another rank submission authority.
            let declaration=self.client.call_async(serde_json::json!({"method":"transfer","request":{
                "operation":"request_writer_delegate_v1","owner":capability["owner"],
                "request":capability["request"],"producer_operation":parent_operation}})).await.map_err(error)?;
            let actual=declaration["publication_delegate"].as_u64();
            let declared=p.inner.publication_delegate;
            if actual!=Some(rank as u64) || declared!=Some(rank) {
                return Err(PyValueError::new_err("worker is not the original publication submission delegate"));
            }

            let (child,allocation)=match &lease {
                HeldLease::Kv(lease)=> {
                    // Physical capabilities may coalesce several components on
                    // one rank. The original producer retains the full logical
                    // publication scope, including those sharing an event.
                    let pools=p.inner.component_pools();
                    (Producer::Kv(kv_sequence::KvProducer::new(lease.begin_activation_fence_for_pools_async(
                        slots,&pools,parent_operation,serving_request,epoch).await.map_err(error)?)),lease.operation)
                },
            };
            let descriptor=omni_flow_data_flow_v2::sdk::frozen_child::FrozenChildDescriptor::from_capabilities(
                allocation,parent_operation,&child.capabilities()).map_err(error)?;
            // The original native submission already checked the parent and
            // returned these capabilities. Return its typed handle without a
            // second await that could lose it if cancellation wins that RPC.
            // Receiving workers still validate the actual relation below.
            let child=crate::frozen_child::FrozenChild::new(child,descriptor,serving_request,epoch);
            self.state.lock().frozen_children.push(child.clone());
            Ok(child)
    }
    async fn complete_frozen_child_locked(&self,descriptor:omni_flow_data_flow_v2::sdk::frozen_child::FrozenChildDescriptor)->PyResult<()> {
            let (rank,stream)={let state=self.state.lock();
                if !state.ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                    return Err(PyRuntimeError::new_err("child completion requires active original writer"));
                }
                (state.rank,if self.host {0}else{state.stream.ok_or_else(||PyRuntimeError::new_err("child completion requires actual bound compute stream"))?})
            };
            descriptor.validate_for_parent(&self.client,&self.capabilities).await.map_err(error)?;
            let allow_empty = {
                let state = self.state.lock();
                match &state.lease {
                    Some(HeldLease::Kv(lease)) => lease.is_striped_unallocated_pools(&self.pools).map_err(error)?,
                    None => false,
                }
            };
            let caps = if allow_empty {
                crate::forward::select_owned_optional(descriptor.capabilities(), Some(rank)).map_err(error)?
            } else {
                crate::forward::select(descriptor.capabilities(), Some(rank))?
            };
            let context=crate::forward::Attach::new(self.client.clone(),self.completions.clone(),self.ordinal,self.host);
            let mut failure=None;
            for grant in context.selected(caps).await {match grant {
                Ok(grant)=> {
                    let result=async {grant.authorize_native()?;if !self.host {grant.record_native(stream)?;}
                        grant.complete_recorded(self.host).await}.await;
                    if let Err(error)=result {if failure.is_none(){failure=Some(error);}}
                },
                Err(error)=>{if failure.is_none(){failure=Some(error);}},
            }}
            if let Some(error)=failure {return Err(error);}
            Ok(())
    }
}

impl WorkerOwner {
    async fn prepare_retained_source_native(self:&Arc<Self>,positions:Vec<usize>,serving_request:u64,epoch:u64)->PyResult<crate::frozen_source::FrozenSource> {
        let owner=self;
            let (parent,rank)={let state=owner.state.lock();
                if !state.ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                    return Err(PyRuntimeError::new_err("retained PD source requires an idle prepared original writer"));
                }
                (state.producer.clone().ok_or_else(||PyRuntimeError::new_err("retained PD parent absent"))?,state.rank)
            };
            if parent.capabilities().iter().any(|cap|cap["participant"]["rank"].as_u64()!=Some(rank as u64)) {
                return Err(PyRuntimeError::new_err("retained PD source spans remote participants"));
            }
            let Producer::Kv(parent)=parent else {
                return Err(PyValueError::new_err("retained prefix export requires original KV read inventory"));
            };
            let source=parent.inner.prepare_retained_source_async(positions,serving_request,epoch,false).await.map_err(error)?;
            owner.state.lock().frozen_sources.push(source.clone());
            Ok(crate::frozen_source::FrozenSource {inner:vec![source]})
    }
    async fn prepare_frozen_source_native(self:&Arc<Self>,slots:Vec<u32>,serving_request:u64,epoch:u64)->PyResult<crate::frozen_source::FrozenSource> {
        let owner=self;
            let (lease,parent,stream,rank)={let state=owner.state.lock();
                if !state.ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                    return Err(PyRuntimeError::new_err("PD source requires an idle prepared original writer"));
                }
                let stream=if owner.host {0}else{state.stream.ok_or_else(||PyRuntimeError::new_err("PD source requires actual compute stream binding"))?};
                (state.lease.clone().ok_or_else(||PyRuntimeError::new_err("PD source requires original publication owner"))?,
                    state.producer.clone().ok_or_else(||PyRuntimeError::new_err("PD source parent producer absent"))?,stream,state.rank)
            };
            let capabilities=parent.capabilities();
            if capabilities.iter().any(|cap|cap["participant"]["rank"].as_u64()!=Some(rank as u64)) {
                return Err(PyRuntimeError::new_err("PD source requires distributed child-fence aggregation for remote participants"));
            }
            if slots.is_empty() || slots.len()>65536 || slots.iter().collect::<std::collections::HashSet<_>>().len()!=slots.len() {
                return Err(PyValueError::new_err("PD source requires unique original writable slots"));
            }
            let Producer::Kv(p)=&parent;
            let parent_operation=p.inner.operation;
            let mut sources=Vec::new();
            let prepared:PyResult<()>=async {
            for slots in slots.chunks(256) {
                let child=match &lease {
                    HeldLease::Kv(lease)=>Producer::Kv(kv_sequence::KvProducer::new(lease.begin_activation_fence_for_pools_async(
                        slots.to_vec(),&owner.pools,parent_operation,serving_request,epoch).await.map_err(error)?)),
                };
                let caps=child.capabilities();
                if caps.iter().any(|cap|cap["participant"]["rank"].as_u64()!=Some(rank as u64)) {
                    return Err(PyRuntimeError::new_err("PD source child expanded beyond local participant"));
                }
                let attach=crate::forward::Attach::new(owner.client.clone(),owner.completions.clone(),owner.ordinal,owner.host);
                let grants=attach.selected(crate::forward::select(caps,None)?).await;
                // Every successful grant is completed even if another attach
                // failed. The original child/request retains uncertain work.
                let mut failure=None;
                for grant in grants {match grant {
                    Ok(grant)=>{
                        let result=async {
                            grant.authorize_native()?;
                            if !owner.host {grant.record_native(stream)?;}
                            grant.complete_recorded(owner.host).await
                        }.await;
                        if let Err(error)=result {if failure.is_none(){failure=Some(error);}}
                    },
                    Err(error)=>{if failure.is_none(){failure=Some(error);}},
                }}
                if let Some(error)=failure {return Err(error);}
                let source=match child {
                    Producer::Kv(p)=>p.inner.prepare_frozen_source_async(serving_request,epoch,false).await.map_err(error)?,
                };
                // Retain on the original guard before returning/continuing:
                // observer cancellation or a later batch error cannot discard
                // its required IO join before the worker lease closes.
                owner.state.lock().frozen_sources.push(source.clone());
                sources.push(source);
            }
            Ok(())
            }.await;
            if let Err(failure)=prepared {
                if let Err(cleanup)=omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource::cancel_and_drain_all_async(&sources).await {
                    return Err(error(DataFlowError::Quarantined(format!(
                        "{failure}; earlier frozen source batch drain unconfirmed: {cleanup}"))));
                }
                // Only already created exports were drained here. The parent
                // and a possibly failed child retain their original cleanup
                // obligations; this error is never a terminal engine receipt.
                return Err(failure);
            }
            Ok(crate::frozen_source::FrozenSource {inner:sources})
    }
}

#[cfg(test)]
mod diagnostic_tests {
    use super::forward_stage_diagnostics_enabled;

    #[test]
    fn forward_stage_diagnostics_use_shared_boolean_semantics() {
        const CHILD:&str="OMNI_TEST_FORWARD_DIAGNOSTICS_EXPECTED";
        if let Ok(expected)=std::env::var(CHILD) {
            assert_eq!(forward_stage_diagnostics_enabled(),expected=="true");
            return;
        }
        // A fresh process avoids mutating environment shared with parallel
        // tests and exercises the actual process-wide SDK OnceLock.
        for value in [None,Some("0"),Some(""),Some("true"),Some("1")] {
            let mut command=std::process::Command::new(std::env::current_exe().unwrap());
            command.args(["--exact","forward_handoff::diagnostic_tests::forward_stage_diagnostics_use_shared_boolean_semantics","--nocapture"])
                .env(CHILD,if value==Some("1") {"true"} else {"false"});
            if let Some(value)=value {command.env("OMNI_FLOW_HISTORY_STAGE_DIAGNOSTICS",value);}
            else {command.env_remove("OMNI_FLOW_HISTORY_STAGE_DIAGNOSTICS");}
            let result=command.output().unwrap();
            assert!(result.status.success(),"switch={value:?}: {}\n{}",String::from_utf8_lossy(&result.stdout),String::from_utf8_lossy(&result.stderr));
            assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"),"child test filter must execute the real switch assertion");
        }
    }
}

#[cfg(test)]
#[path="forward_handoff/request_mount_tests.rs"]
mod request_mount_tests;

#[cfg(test)]
#[path="forward_handoff/component_wire_tests.rs"]
mod component_wire_tests;

// Pure native metadata/activation operations shared by the original Python
// projections and Rust request preparation; none performs MM IO.
impl WorkerGuard {
    pub(crate) fn placement_for_request_native(&self,plan:&crate::request_plan::WriterGroup,rank:u32,request_slots:&[u32],held:bool)->PyResult<(Arc<PlacementReceipt>,Vec<u32>,Option<Vec<u32>>)> {
        self.placement_for_request_owned(plan,rank,request_slots,held).map_err(error)
    }
    pub(crate) fn placement_for_request_owned(
        &self,
        plan: &crate::request_plan::WriterGroup,
        rank: u32,
        request_slots: &[u32],
        held: bool,
    ) -> omni_flow_data_flow_v2::types::Result<(Arc<PlacementReceipt>, Vec<u32>, Option<Vec<u32>>)> {
        let (typed, slots) = {
            let state = self.inner.state.lock();
            if !state.ready
                || state.closed
                || state.recording
                || state.recorded
                || state.checkpoint_pending
            {
                return Err(DataFlowError::Invalid(("worker guard is not ready for placement").into()));
            }
            if rank != state.rank
                || plan.local_pools.len() != self.inner.pools.len()
                || plan
                    .local_pools
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len()
                    != plan.local_pools.len()
                || plan
                    .local_pools
                    .iter()
                    .any(|pool| pool.is_empty() || !self.inner.pools.contains(pool))
            {
                return Err(DataFlowError::Invalid(("component placement pools or rank differ from worker registration").into()));
            }
            check_kv_component_lease(&state)?;
            let receipt=state.component_slots.as_ref().and_then(ComponentSlots::receipt)
                .ok_or_else(||DataFlowError::Invalid("prepared KV component projection absent".into()))?;
            (receipt,state.slots.clone())
        };
        let receipt=typed.validate(&plan.local_pools,rank)?;
        if let Some(group) = &plan.resource_group {
            let kind = serde_json::to_value(&group.kind)
                ?;
            if receipt.components.iter().any(|row| {
                row.resource_group.as_ref().is_none_or(|actual| {
                    actual.group_id != group.group_id || Some(actual.kind.as_str()) != kind.as_str()
                })
            }) {
                return Err(DataFlowError::Invalid(("prepared component resource group differs from native handoff").into()));
            }
        }
        if let Some(first) = receipt.components.first() {
            if receipt.components.iter().skip(1).any(|row| {
                row.slots != first.slots
                    || row.canonical_positions != first.canonical_positions
                    || row.position_space != first.position_space
            }) {
                return Err(DataFlowError::Invalid(("page-forward requires separate engine tables for independent component placements").into()));
            }
        }
        if held && plan.publishable {
            let end = plan
                .first
                .checked_add(slots.len())
                .ok_or_else(|| DataFlowError::Invalid(("held writer slot range overflow").into()))?;
            if request_slots.get(plan.first..end) != Some(slots.as_slice()) {
                return Err(DataFlowError::Invalid(("held writer local slots differ from engine slots").into()));
            }
        }
        // Match the original handoff's absolute span convention. A non-held
        // KV guard exposes its complete local engine table; history keeps the
        // request table and its already-selected writable suffix. Neither is
        // interchangeable with a held guard's pre-bound local span.
        // Context-managed request writers also bind an activation span, even
        // when session_hold is false. state.slots then contains only that
        // writable span. The validated allocation receipt remains the owner
        // of the complete engine table, including the cached read prefix.
        let full_token_slots = if !held && plan.publishable {
            let first=receipt.components.first().ok_or_else(||DataFlowError::Invalid("KV placement has no components".into()))?;
            Some(first.slots.iter().copied().map(u32::try_from)
                .collect::<std::result::Result<Vec<_>,_>>()
                .map_err(|_|DataFlowError::Invalid("KV placement slot exceeds engine index".into()))?)
        } else {None};
        let span = if !plan.publishable || held {slots} else {
            full_token_slots.as_ref().expect("non-held KV allocation table")
                .get(plan.first..).ok_or_else(|| DataFlowError::Invalid(("non-held writer prefix is outside its original local table").into()))?.to_vec()
        };
        Ok((Arc::new(receipt), span, full_token_slots))
    }
    pub(crate) fn bind_stream_native(&self,stream:u64)->PyResult<()> {self.bind_stream_owned(stream).map_err(error)}
    pub(crate) fn preflight_stream_native(&self,stream:u64)->Result<(),BindStreamError> {
        check_stream_state(&self.inner.state.lock(),Some(stream))
    }
    pub(crate) fn preflight_stream_owned(&self,stream:u64)->omni_flow_data_flow_v2::types::Result<()> {
        self.preflight_stream_native(stream).map_err(|failure|match failure {
            BindStreamError::NotReady=>DataFlowError::Busy("worker guard is not ready for compute".into()),
            BindStreamError::StreamChanged=>DataFlowError::Invalid("prepared writer stream changed".into()),
        })
    }
    pub(crate) fn bind_stream_owned(&self,stream:u64)->omni_flow_data_flow_v2::types::Result<()> {
        bind_stream_state(&mut self.inner.state.lock(),Some(stream)).map_err(|failure|match failure {
            BindStreamError::NotReady=>DataFlowError::Busy("worker guard is not ready for compute".into()),
            BindStreamError::StreamChanged=>DataFlowError::Invalid("prepared writer stream changed".into()),
        })
    }
    pub(crate) fn record_completion_native(&self)->PyResult<()> {self.record_completion_owned().map_err(error)}
    pub(crate) fn record_completion_owned(&self) -> omni_flow_data_flow_v2::types::Result<()> {
        let mut state = self.inner.state.lock();
        if state.recorded {
            return Ok(());
        }
        let stream = state.stream.unwrap_or(0);
        state.recording = true;
        if !self.inner.host && state.output_copies.is_empty() && !state.output_copy_pending {
            while state.recorded_grants < state.grants.len() {
                match state.grants[state.recorded_grants].record_owned(stream) {
                    Ok(()) => { state.recorded_grants += 1; }
                    Err(DataFlowError::Busy(_)) => {
                        // Checkpoint event is still draining asynchronously on GPU;
                        // defer terminal record to wait_locked_native which awaits
                        // wait_checkpoint_owned() before recording completion.
                        break;
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        state.recorded = true;
        Ok(())
    }
    pub(crate) fn bind_completion_templates_native(&self,first:usize,templates:String)->PyResult<()> {
        self.bind_completion_templates_owned(first,templates).map_err(error)
    }
    pub(crate) fn bind_completion_templates_owned(
        &self,
        first: usize,
        templates: String,
    ) -> omni_flow_data_flow_v2::types::Result<()> {
        let mut state = self.inner.state.lock();
        if !state.ready || state.closed {
            return Err(DataFlowError::Invalid(("completion templates require an active writer").into()));
        }
        // A replay of this owner's exact immutable descriptor has already
        // passed every plan/authority check. Liveness is still checked above.
        if let Some((prior_first, original, _)) = &state.completion_templates {
            if *prior_first != first {
                return Err(DataFlowError::Invalid(("original writer completion templates changed").into()));
            }
            if original == &templates {
                return Ok(());
            }
        }
        let original = templates;
        let templates: Vec<omni_flow_data_flow_v2::sdk::publication::CompletionTemplate> =
            serde_json::from_str(&original)?;
        if templates.is_empty() {
            return Err(DataFlowError::Invalid(("completion templates require an active writer").into()));
        }
        for (index, template) in templates.iter().enumerate() {
            if template.first != index * 256 {
                return Err(DataFlowError::Invalid(("completion template span order").into()));
            }
            template.check()?;
            check_worker_publication_owned(&self.inner, &template.plan, state.rank)?;
        }
        if let Some((_, _, prior)) = &state.completion_templates {
            if serde_json::to_value(prior)?
                != serde_json::to_value(&templates)
                    ?
            {
                return Err(DataFlowError::Invalid(("original writer completion templates changed").into()));
            }
        } else {
            state.completion_templates = Some((first, original, templates));
        }
        Ok(())
    }
    pub(crate) fn bind_span_native(&self,first:usize,page_size:usize,slots:Vec<u32>)->PyResult<()> {
        self.bind_span_owned(first,page_size,slots).map_err(error)
    }
    pub(crate) fn bind_span_owned(
        &self,
        first: usize,
        page_size: usize,
        slots: Vec<u32>,
    ) -> omni_flow_data_flow_v2::types::Result<()> {
        let mut state = self.inner.state.lock();
        if !state.ready
            || state.closed
            || state.recorded
            || state.activation_start.is_some()
            || state.checkpoint_pending
        {
            return Err(DataFlowError::Invalid(("writer span binding requires an idle prepared owner").into()));
        }
        if state.state_group.is_some() {
            return Err(DataFlowError::Invalid(("writer span differs from original producer slots/page size").into()));
        }
        if state.page_size.is_none() {
            let (mut canonical, mut local, size, workspace_tail) = {
                let Some(Producer::Kv(producer)) = &state.producer else {
                    return Err(DataFlowError::Invalid(("prepared KV producer absent").into()));
                };
                let tail = state.component_slots.as_ref()
                    .and_then(ComponentSlots::receipt)
                    .and_then(|receipt| receipt.components.first().and_then(|comp| {
                        comp.slot_roles.as_ref().map(|roles| {
                            roles.iter().rev().take_while(|role| role.as_str() == "workspace").count()
                        })
                    }))
                    .unwrap_or(0);
                // KV allocations carry slot geometry, not token counts.
                // Freeze the engine's page size at the first valid binding;
                // physical access remains restricted by the original ticket.
                (
                    producer.inner.canonical_slots()?,
                    producer
                        .inner
                        .local_span_slots(&self.inner.pools, state.rank)
                        ?,
                    page_size,
                    tail,
                )
            };
            if workspace_tail > 0
                && slots.len().checked_add(workspace_tail) == Some(canonical.len())
                && canonical.len() == local.len()
                && canonical[..slots.len()] == slots[..]
            {
                canonical.truncate(slots.len());
                local.truncate(slots.len());
            }
            if page_size == 0 || slots.is_empty() || slots != canonical || page_size != size {
                return Err(DataFlowError::Invalid(("writer span differs from original producer slots/page size").into()));
            }
            state.canonical_slots = canonical;
            state.slots = local;
            state.page_size = Some(size);
        }
        if page_size == 0
            || slots.is_empty()
            || slots != state.canonical_slots
            || state.page_size.is_some_and(|size| size != page_size)
        {
            return Err(DataFlowError::Invalid(("writer span differs from original producer slots/page size").into()));
        }
        let begin = first
            .checked_mul(page_size)
            .ok_or_else(|| DataFlowError::Invalid(("writer span overflow").into()))?;
        let end = first
            .checked_add(slots.len())
            .and_then(|end| end.checked_mul(page_size))
            .ok_or_else(|| DataFlowError::Invalid(("writer span overflow").into()))?;
        if state.span.is_some_and(|old| old != (begin, end)) {
            return Err(DataFlowError::Invalid(("retained writer span position changed").into()));
        }
        state.span = Some((begin, end));
        Ok(())
    }
    pub(crate) fn bind_resource_group_native(&self,group_id:String)->PyResult<()> {
        self.bind_resource_group_owned(group_id).map_err(error)
    }
    pub(crate) fn bind_resource_group_owned(&self, group_id: String) -> omni_flow_data_flow_v2::types::Result<()> {
        let mut state = self.inner.state.lock();
        if !state.ready
            || state.closed
            || state.recorded
            || state.activation_start.is_some()
            || state.checkpoint_pending
            || state.span.is_some()
        {
            return Err(DataFlowError::Invalid(("resource group binding requires idle prepared writer").into()));
        }
        let (canonical, local, rows) = {
            let (Some(HeldLease::Kv(lease)), Some(Producer::Kv(producer))) =
                (&state.lease, &state.producer)
            else {
                return Err(DataFlowError::Invalid(("prepared KV lease/producer absent").into()));
            };
            (
                producer.inner.canonical_slots()?,
                producer
                    .inner
                    .local_span_slots(&self.inner.pools, state.rank)
                    ?,
                lease
                    .local_component_bindings(&self.inner.pools)
                    ?,
            )
        };
        if rows.is_empty()
            || rows.iter().any(|row| {
                row["resource_group"]["group_id"].as_str() != Some(group_id.as_str())
                    || !matches!(
                        row["resource_group"]["kind"].as_str(),
                        Some("state_slots" | "window_pages" | "workspace_slots")
                    )
            })
        {
            return Err(DataFlowError::Invalid(("retained resource group differs from native placement").into()));
        }
        if state
            .state_group
            .as_ref()
            .is_some_and(|old| old != &group_id)
        {
            return Err(DataFlowError::Invalid(("retained resource group changed").into()));
        }
        state.canonical_slots = canonical;
        state.slots = local;
        state.state_group = Some(group_id);
        Ok(())
    }
    pub(crate) fn begin_activation_native(&self,start:usize)->PyResult<WorkerActivation> {self.begin_activation_owned(start).map_err(error)}
    pub(crate) fn begin_activation_owned(&self, start: usize) -> omni_flow_data_flow_v2::types::Result<WorkerActivation> {
        self.begin_activation_with_cursor_policy(start, false)
    }
    pub(crate) fn begin_peer_synced_activation_owned(&self, start: usize) -> omni_flow_data_flow_v2::types::Result<WorkerActivation> {
        self.begin_activation_with_cursor_policy(start, true)
    }
    fn begin_activation_with_cursor_policy(&self, start: usize, allow_peer_cursor_sync: bool) -> omni_flow_data_flow_v2::types::Result<WorkerActivation> {
        let mut state = self.inner.state.lock();
        if state
            .request_mount
            .as_ref()
            .is_some_and(|mounted| mounted.activation.is_some())
        {
            return Err(DataFlowError::Invalid(("previous request projection is still mounted on this writer").into()));
        }
        if !state.ready
            || !state.checkpoint_ready
            || state.closed
            || state.recorded
            || state.checkpoint_pending
            || state.activation_start.is_some()
            || state.recording
            || !state.output_copies.is_empty()
            || state.output_copy_pending
            || state.output_copy_failed.is_some()
        {
            return Err(DataFlowError::Invalid(("retained writer is not idle").into()));
        }
        if let Some((first, end)) = state.span {
            if !(first..=end).contains(&start) {
                return Err(DataFlowError::Invalid(("writer activation cursor outside original span").into()));
            }
        } else if state.state_group.is_none() {
            return Err(DataFlowError::Invalid(("writer span or resource group must be bound before activation").into()));
        }
        if !allow_peer_cursor_sync && state.cursor.is_some_and(|cursor| cursor != start) {
            return Err(DataFlowError::Invalid(("retained writer continuation cursor changed").into()));
        }
        if allow_peer_cursor_sync {
            state.cursor = Some(start);
        }
        let activation = Arc::new(Activation {
            completed: AtomicBool::new(false),
            changed: omni_native_runtime::io::Notify::new(),
        });
// Keep replay results until the original activation is replaced. An
// uncertain or failed receipt is never discarded by successor admission.
state.publication_receipts.retain(|entry| !(entry.publication_context.is_some() && entry.observed));
state.activation_start = Some(start);

        state.activation = Some(activation.clone());
        Ok(WorkerActivation {
            owner: self.inner.clone(),
            activation,
        })
    }
    pub(crate) fn retain_native(&self)->PyResult<()> {self.retain_owned().map_err(error)}
    pub(crate) fn retain_owned(&self) -> omni_flow_data_flow_v2::types::Result<()> {
        let state = self.inner.state.lock();
        if !state.ready || !state.checkpoint_ready || state.closed || state.recorded {
            return Err(DataFlowError::Invalid(("only a prepared checkpoint writer can be retained").into()));
        }
        let key = (self.inner.ticket.clone(), state.rank);
        let registry = self
            .inner
            .registry
            .upgrade()
            .ok_or_else(|| DataFlowError::Invalid(("worker registry closed").into()))?;
        let _admission=registry.admit_registration_owned()?;
        let mut workers = registry.workers.lock();
        if let Some(previous) = workers.get(&key) {
            if !Arc::ptr_eq(&previous.inner, &self.inner) {
                return Err(DataFlowError::Invalid(("writer identity already has another owner").into()));
            }
        } else {
            workers.insert(key, self.clone());
        }
        self.inner.held.store(true, Ordering::Release);
        Ok(())
    }
    pub(crate) fn prepare_checkpoints_native(&self)->PyResult<()> {self.prepare_checkpoints_owned().map_err(error)}
    pub(crate) fn prepare_checkpoints_owned(&self) -> omni_flow_data_flow_v2::types::Result<()> {
        let mut state = self.inner.state.lock();
        if !state.ready
            || state.closed
            || state.recorded
            || state.recording
            || state.checkpoint_pending
        {
            return Err(DataFlowError::Invalid(("checkpoint preparation requires an idle live writer").into()));
        }
        if !state.checkpoint_ready {
            for grant in &state.grants {
                grant.prepare_checkpoints_owned()?;
            }
            state.checkpoint_ready = true;
        }
        Ok(())
    }
}

impl WorkerGuard {
    fn completion_plan_native(&self,first:usize,stop:usize)->PyResult<(String,String,Vec<u32>)> {
        self.completion_plan_owned(first,stop).map_err(error)
    }
    fn completion_plan_owned(&self,first:usize,stop:usize)->omni_flow_data_flow_v2::types::Result<(String,String,Vec<u32>)> {
        self.with_completion_template_owned(first,stop,|template,first,stop|template.select(first,stop))
    }
    pub(crate) fn completion_descriptor_owned(&self,first:usize,stop:usize)->omni_flow_data_flow_v2::types::Result<String> {
        self.with_completion_template_owned(first,stop,|template,first,stop|template.select_descriptor(first,stop))
    }
    pub(crate) fn last_stream_owned(&self)->Option<u64> {
        let state=self.inner.state.lock();
        if self.inner.host {None} else {state.stream}
    }
    fn with_completion_template_owned<T>(&self,first:usize,stop:usize,
        select:impl FnOnce(&omni_flow_data_flow_v2::sdk::publication::CompletionTemplate,usize,usize)->omni_flow_data_flow_v2::types::Result<T>)
        ->omni_flow_data_flow_v2::types::Result<T> {
            let state=self.inner.state.lock();
            if !state.ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                return Err(DataFlowError::Busy("completion planning requires an active writer".into()));
            }
            let (base,_,templates)=state.completion_templates.as_ref().ok_or_else(||DataFlowError::Busy("master completion templates absent".into()))?;
            let first=first.checked_sub(*base).ok_or_else(||DataFlowError::Invalid("completion precedes writer".into()))?;
            let stop=stop.checked_sub(*base).ok_or_else(||DataFlowError::Invalid("completion precedes writer".into()))?;
            let template=templates.get(first/256).ok_or_else(||DataFlowError::Invalid("completion outside writer".into()))?;
            select(template,first,stop)

    }
}

impl WorkerGuard {
    fn submit_publication_completion_native(&self,descriptor:&str,completion_stream:Option<u64>)->PyResult<()> {
        self.submit_publication_completion_owned(descriptor,completion_stream).map_err(error)
    }
    fn submit_publication_completion_owned(&self, descriptor:&str, completion_stream:Option<u64>)->omni_flow_data_flow_v2::types::Result<()> {
        self.submit_publication_completion_scoped_owned(None,descriptor,completion_stream,None)
    }
    pub(crate) fn submit_request_publication_completion_owned(&self,request:&Arc<crate::retained_forward::request_state::PreparedRequestState>,
        activation:Option<&WorkerActivation>,descriptor:&str,completion_stream:Option<u64>)->omni_flow_data_flow_v2::types::Result<()> {
        if activation.is_some_and(|value|!Arc::ptr_eq(&value.owner,&self.inner)) {return Err(DataFlowError::Stale("publication activation belongs to another worker".into()));}
        self.submit_publication_completion_scoped_owned(Some((request,activation)),descriptor,completion_stream,None)
    }
/// Final invocation submission after the original request's physical ACK.
/// It reuses the same child/fence machinery without reopening its mount.
pub(crate) fn final_publication_owned(&self,context:omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane,
    plan:omni_flow_data_flow_v2::sdk::publication::PublicationPlan)
    ->omni_flow_data_flow_v2::types::Result<std::pin::Pin<Box<dyn std::future::Future<Output=Result<(),crate::sequence_cleanup::Failure>>+Send>>> {
    plan.check()?;
    if context.owner!=plan.owner {return Err(DataFlowError::Invalid("final publication owner changed".into()));}
    let activation=self.inner.state.lock().activation.clone()
        .ok_or_else(||DataFlowError::Invalid("final publication lacks original activation".into()))?;
    let guard=self.clone();
    Ok(Box::pin(async move {
        guard.inner.wait_activation_quiesce_owned(&activation, true).await?;
        let _lane=guard.inner.lane.lock_async().await;
        guard.inner.observe_activation_publications_native(&activation).await?;
        // Original worker submissions may cover part or all of the final
        // suffix already. Reuse their physically observed descriptors from
        // this exact activation/context; never create competing child writers.
        let mut plan=plan;
        {
            let state=guard.inner.state.lock();
            for receipt in &state.publication_receipts {
                if !receipt.observed || !receipt.physical_drained
                    || !publication_in_activation(receipt.activation.as_ref(),&activation)
                    || !receipt.publication_context.is_some_and(|original|
                        original.owner==context.owner && original.request==context.request && original.context==context.context) {continue;}
                let original:omni_flow_data_flow_v2::sdk::publication::PublicationPlan=serde_json::from_str(&receipt.canonical).map_err(DataFlowError::from)?;
                if original.owner!=plan.owner || original.request!=plan.request
                    || original.allocation_operation!=plan.allocation_operation || original.parent_operation!=plan.parent_operation {continue;}
                for rank in &mut plan.ranks {
                    if let Some(covered)=original.ranks.iter().find(|prior|prior.participant==rank.participant && prior.branch==rank.branch) {
                        rank.indices.retain(|index|!covered.indices.contains(index));
                    }
                }
            }
        }
        if plan.ranks.iter().all(|rank|rank.indices.is_empty()) {return Ok(());}
        plan.check()?;
        let stream={let state=guard.inner.state.lock();if guard.inner.host {None}else{state.stream}};
        guard.submit_publication_completion_scoped_owned(None,&serde_json::to_string(&plan).map_err(DataFlowError::from)?,stream,
            Some((context,activation.clone())))?;
        guard.inner.observe_activation_publications_native(&activation).await
    }))
}
    fn submit_publication_completion_scoped_owned(&self,scope:Option<(&Arc<crate::retained_forward::request_state::PreparedRequestState>,Option<&WorkerActivation>)>,
        descriptor:&str,completion_stream:Option<u64>,final_context:Option<(omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane,Arc<Activation>)>)->omni_flow_data_flow_v2::types::Result<()> {
        self.submit_publication_completion_after_owned(scope,descriptor,completion_stream,final_context,std::future::ready(()))
    }
    // The ordinary path's ready future is zero-state. Tests can suspend the
    // same accepted submission before IO without adding a runtime registry or
    // replacing its original receipt/fence machinery.
    fn submit_publication_completion_after_owned(&self,scope:Option<(&Arc<crate::retained_forward::request_state::PreparedRequestState>,Option<&WorkerActivation>)>,
        descriptor:&str,completion_stream:Option<u64>,final_context:Option<(omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane,Arc<Activation>)>,
        before_submit:impl std::future::Future<Output=()>+Send+'static)->omni_flow_data_flow_v2::types::Result<()> {
        let owner=self.inner.clone();
            let plan:omni_flow_data_flow_v2::sdk::publication::PublicationPlan=serde_json::from_str(&descriptor)
                ?;
            plan.check()?;
            let original_context: Option<omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane> = None;
            let mut state=owner.state.lock();
            let expected=scope.and_then(|(_,activation)|activation.map(|value|value.activation.clone()));
if let Some((context,activation))=&final_context {
    if context.owner!=plan.owner || state.request_mount.is_some()
        || !state.activation.as_ref().is_some_and(|current|Arc::ptr_eq(current,activation))
        || !activation.completed.load(Ordering::Acquire) || state.checkpoint_failed
        || state.checkpoint_pending || state.activation_start.is_some() {
        return Err(DataFlowError::Stale("final publication requires the exact physically completed unmounted activation".into()));
    }
}

            match scope {
                Some((request,_)) if !state.request_mount.as_ref().is_some_and(|mount|mount.matches(request,&expected))
                    || !same_activation(&state.activation,&expected)=>{
                    return Err(DataFlowError::Stale("publication request mount changed".into()));
                },
                None if state.request_mount.is_some()=>{
                    return Err(DataFlowError::Invalid("mounted publication requires its original request activation".into()));
                },
                _=>{},
            }
            if !state.ready || state.closed || state.recorded || state.recording || state.checkpoint_pending {
                return Err(DataFlowError::Busy("publication completion requires active original writer".into()));
            }
            let striped_unallocated = match &state.lease {
                Some(HeldLease::Kv(lease)) => lease.is_striped_unallocated_pools(&owner.pools)?,
                None => false,
            };
            let rank_in_plan = plan.ranks.iter().any(|rank| rank.participant.rank == state.rank);
            let caps=&owner.capabilities;
            if caps.is_empty() || caps.iter().any(|cap|cap["owner"]!=json!(plan.owner)
                || cap["request"]!=plan.request || cap["operation"]!=plan.parent_operation)
                || (!rank_in_plan && !striped_unallocated) {
                return Err(DataFlowError::Invalid("publication plan differs from original worker scope".into()));
            }
            check_worker_publication_owned(&owner,&plan,state.rank)?;
            if owner.host != completion_stream.is_none() {
                return Err(DataFlowError::Invalid("host publication requires None; device publication requires an explicit completion stream".into()));
            }
            if !owner.host && state.stream.is_none() {
                return Err(DataFlowError::Busy("publication requires a bound original writer".into()));
            }
            let canonical=serde_json::to_string(&plan)?;
            if let Some(entry)=state.publication_receipts.iter().find(|entry|entry.operation==plan.producer_operation) {
                return if entry.canonical==canonical && entry.stream==completion_stream
                    && entry.final_context.as_ref()==final_context.as_ref().map(|(context,_)|context) {Ok(())}else{Err(DataFlowError::Invalid("publication replay changed original plan".into()))};
            }
            if state.request_mount.as_ref().is_some_and(|mount|mount.submissions_closed) {
                return Err(DataFlowError::Busy("request publication submissions are closed".into()));
            }
            // Retained exact replay above does not admit new work. A completed
            // activation cannot accept a new submission before its successor.
            if final_context.is_none() && state.activation.as_ref().is_some_and(|activation|activation.completed.load(Ordering::Acquire)) {
                return Err(DataFlowError::Busy("publication activation already completed".into()));
            }
            if !rank_in_plan {
                return Ok(());
            }
            let rank=state.rank;
            let compute:std::pin::Pin<Box<dyn std::future::Future<Output=std::result::Result<Option<omni_flow_data_flow_v2::memory::ComputeStreamProof>,DataFlowError>>+Send>>=
                if owner.host {Box::pin(async {Ok(None)})} else {
                    let captured=omni_flow_data_flow_v2::memory::record_compute_stream(owner.ordinal,completion_stream.expect("validated device boundary"))?;
                    Box::pin(async move {captured.await.map(Some)})
                };
            let (resolve,pending)=omni_native_runtime::promise::promise();
            let activation=state.activation.clone();
            let publication_context=final_context.as_ref().map(|(context,_)|*context)
                .or_else(||scope.and_then(|(request,_)|request.plan.publication_context))
                .or(plan.publication_context).or(original_context);
            state.publication_receipts.push(WorkerPublicationReceipt {
                operation:plan.producer_operation,canonical,stream:completion_stream,
                receipt:PublicationReceipt::new(pending),activation,
                source:scope.map(|(request,_)|Arc::downgrade(request)),
                final_context:final_context.as_ref().map(|(context,_)|context.clone()),publication_context,observed:false,physical_drained:false,
            });
            let final_submission=final_context.is_some();
            if final_submission {state.recording=true;}
            drop(state);
            let task_owner=owner.clone();
            omni_native_runtime::task::Task::try_spawn_background(async move {
                let mut compute_drained=false;
                let mut cancelled_admission=false;
                let result=async {
                    before_submit.await;
                    // Even rejected admission must join the captured compute fact.
                    let use_joined=!task_owner.host;
                    let admitted=plan.submit_with_context_and_participants(&task_owner.client,publication_context,use_joined).await;
                    let physical=compute.await;
                    let proof=physical.map_err(CopyFailure::from)?;
                    compute_drained=true;
                    cancelled_admission=matches!(&admitted,Err(DataFlowError::Cancelled));
                    let physical_participants=admitted.map_err(CopyFailure::from)?;
                    let capabilities:Vec<_>=match physical_participants {
                        Some(participants)=>participants.into_iter()
                            .filter(|participant|participant.rank==rank)
                            .map(|participant|omni_flow_data_flow_v2::service::protocol::ProducerAttach {
                                owner:plan.owner,request:plan.request,operation:plan.producer_operation,participant
                            }).collect(),
                        None=>plan.ranks.iter().filter(|item|item.participant.rank==rank)
                            .map(|item|omni_flow_data_flow_v2::service::protocol::ProducerAttach {
                                owner:plan.owner,request:plan.request,operation:plan.producer_operation,participant:item.participant
                            }).collect(),
                    };
                    let context=crate::forward::Attach::new(task_owner.client.clone(),task_owner.completions.clone(),task_owner.ordinal,task_owner.host);
                    let grants=context.selected_with_error(capabilities,std::convert::identity).await;
                    let completions=omni_native_runtime::task::collect_bounded(grants.into_iter().map(|grant| {
                        let proof=&proof;
                        let host=task_owner.host;
                        async move {
                            let grant=match grant {
                                Ok(grant)=>grant,
                                Err(DataFlowError::Cancelled)=>return Ok(true),
                                Err(failure)=>return Err(failure),
                            };
                            grant.authorize_owned()?;
                            if let Some(proof)=proof {grant.record_completed_compute_owned(proof)?;}
                            grant.complete_recorded_owned(host).await?;
                            Ok(false)
                        }
                    }),std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await;
                    let mut attach_cancelled=false;
                    let mut failures=Vec::new();
                    for result in completions {
                        match result {
                            Ok(cancelled)=>attach_cancelled |= cancelled,
                            Err(failure)=>failures.push(CopyFailure::from(failure)),
                        }
                    }
                    CopyFailure::combine("publication child attachment failed",failures,false)?;
                    if attach_cancelled {
                        // Admission succeeded. A rejected attachment alone cannot
                        // confirm that other ranks finished using this child.
                        plan.confirm_cancellation(&task_owner.client).await.map_err(CopyFailure::from)?;
                        task_owner.state.lock().publication_cancelled=true;
                    }
                    Ok(())
                }.await;
                let outcome=if let Err(failure)=result {
                    let child=omni_flow_data_flow_v2::sdk::frozen_child::FrozenChildDescriptor {
                        owner:plan.owner,request:plan.request,allocation_operation:plan.allocation_operation,
                        parent_operation:plan.parent_operation,child_operation:plan.producer_operation,
                        participants:plan.ranks.iter().map(|rank|rank.participant).collect()};
                    let drain=child.cancel_and_drain_unexported(&task_owner.client).await;
                    let physical_drained=compute_drained && drain.is_ok();
                    let mut details=vec![failure];
                    if let Err(failure)=drain {details.push(CopyFailure::from(failure));}
                    let result=if cancelled_admission && physical_drained {
                        task_owner.state.lock().publication_cancelled=true;
                        Ok(())
                    } else {Err(CopyFailure::Group("native publication failed",details))};
                    PublicationOutcome {result,compute_drained,physical_drained}
                } else {PublicationOutcome {result:Ok(()),compute_drained:true,physical_drained:true}};
                if final_submission {task_owner.state.lock().recording=false;}
                resolve.resolve(outcome);
            }).map_err(|reason|DataFlowError::Quarantined(reason.into()))

    }
}

impl WorkerGuard {
    fn publication_delegate_native(&self)->PyResult<bool> {self.publication_delegate_owned().map_err(error)}
    fn publication_delegate_owned(&self)->omni_flow_data_flow_v2::types::Result<bool> {
        let state=self.inner.state.lock();
        if !state.ready || state.closed {return Err(DataFlowError::Busy("publication delegate requires active original writer".into()));}
        let declared=match state.producer.as_ref() {
            Some(Producer::Kv(value))=>value.inner.publication_delegate,
            None=>{
                // Completion-only workers need not import the producer. Their
                // original ticket still carries the controller declaration.
                let ticket:Value=serde_json::from_str(&self.inner.ticket)
                    ?;
                ticket.get("publication_delegate").and_then(Value::as_u64)
                    .and_then(|rank|u32::try_from(rank).ok())
            },
        }.ok_or_else(||DataFlowError::Invalid("original writer has no publication delegate declaration".into()))?;
        Ok(declared==state.rank)

    }
}

impl WorkerGuard {
    fn check_output_capture_state(state:&WorkerState)->PyResult<()> {
        if !state.ready || state.closed || state.recorded || state.recording || state.checkpoint_pending
            || state.output_copy_pending || state.output_copy_failed.is_some() || state.output_copies.len()>=4096 {
            Err(PyRuntimeError::new_err("output capture requires an active unrecorded worker"))
        }else{Ok(())}
    }
    fn check_output_capture_native(&self)->PyResult<()> {
        Self::check_output_capture_state(&self.inner.state.lock())
    }
    fn append_output_capture_native(&self,copy:crate::grant::PreparedTensorCopy)->PyResult<()> {
        let mut state=self.inner.state.lock();
        Self::check_output_capture_state(&state)?;
        state.output_copies.push(copy);
        Ok(())
    }
}

fn request_publication_receipt_matches(
    source:Option<&std::sync::Weak<crate::retained_forward::request_state::PreparedRequestState>>,
    origin:Option<&Arc<Activation>>,
    request:&Arc<crate::retained_forward::request_state::PreparedRequestState>,
    expected:Option<&Arc<Activation>>,
)->bool {
    source.is_some_and(|source|std::sync::Weak::ptr_eq(source,&Arc::downgrade(request)))
        && expected.map_or_else(||origin.is_none(),|expected|publication_in_activation(origin,expected))
}

#[cfg(test)]
#[path="forward_handoff/final_publication_tests.rs"]
mod final_publication_tests;
