//! One synchronous numerical invocation borrowing the original G4 request state.
//!
//! Claims, accepted IO, publication receipts and terminal cleanup stay on their
//! existing Registry/WorkerOwner/NativeGrantBatch. This batch owns invocation
//! metadata and exclusive projection borrows, never another resource scope.
#[path="request_batch_checkpoint.rs"]
mod checkpoint;
#[path="request_batch_scope.rs"]
mod scope;
#[path="request_batch_layout.rs"]
mod layout;
#[path="request_batch_verify.rs"]
pub(crate) mod verify;
#[path="request_batch_outputs.rs"]
mod outputs;
#[path="request_batch_numeric.rs"]
mod numeric;
#[path="request_batch_token_outputs.rs"]
mod token_outputs;
#[path="request_batch_bundle.rs"]
mod bundle;
#[path="request_batch_sample.rs"]
mod sample;
#[path="request_batch_inputs.rs"]
mod inputs;
pub(crate) use inputs::clear_pinned_h2d_rings;
#[path="request_batch_driver.rs"]
pub(crate) mod driver;
#[path="request_batch_owned.rs"]
pub(crate) mod owned;
pub(crate) use layout::{NativeNumericalLayout,NumericalStateSlots};
pub(crate) use scope::{NativeNumericalExecution,NativeNumericalScope,clear_terminal_numerical_projection};
#[cfg(test)]
#[path="request_batch_receipt_tests.rs"]
mod receipt_tests;

use super::batch::{self, RowProjection, SelectedWrite, SlotSlice, SpanProjection, WorkerRow};
use crate::retained_forward::{
    request_preparation::NativePreparedRequest,
    request_state::{PreparedRequestState, ProjectionBorrow},
    request_workers::{ComputeContext, RequestWorker},
};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::{PyRuntimeError, PyValueError}, prelude::*, types::PyModule};
use serde_json::{json, Map, Value};
use std::{collections::HashSet, sync::Arc};
use omni_flow_data_flow_v2::types::{DataFlowError,Result as NativeResult};
use crate::sequence_cleanup::Failure;

/// Persistent metadata is attached to the original request resources. A verify
/// proposal is not accepted output and cannot advance the publication cursor.
/// No guard, grant, lease, claim or replacement completion receipt is kept here.
#[derive(Default)]
pub(crate) struct ForwardLedger {
    pub(crate) verify: Option<VerifyWrite>,
    copy_unknown: Option<CopyUnknown>,
    // The accepted operation retains its result here before notifying. A lost
    // compute observer cannot erase an unobserved result or authorize retirement.
    copy_receipt: Option<Arc<CopyReceipt>>,
    pub(crate) restored: bool,
    pub(crate) initialized_auxiliary: std::collections::BTreeSet<String>,
    pub(crate) checkpoint_recent: Vec<(usize,usize)>,
    pub(crate) checkpoint_forward_end: usize,
    pub(crate) checkpoint_anchor_end: usize,
    pub(crate) completed_anchors: std::collections::BTreeMap<usize,usize>,
    pub(crate) pending_checkpoints: Vec<checkpoint::PendingCheckpoint>,
    pub(crate) terminal_checkpoint: Option<(usize,usize)>,
    // Numerical terminal selection only. Actual fields/header and publication
    // fences remain on checkpoint_recent/original receipts.
    requested_terminal_end: Option<usize>,
    // Numerical planes and independent actual group slots, retained on the
    // SAME request only until its original terminal copy/clear boundary.
    terminal_layout: Option<(NativeNumericalLayout, NumericalStateSlots)>,
    pub(crate) device_checkpoint_ring: Option<checkpoint::DeviceCheckpointRing>,
    terminal_restored: bool,
    // Business projection only. Actual publication receipts stay on the
    // original workers. Incremental proofs/rows are moved exactly once.
    output_metadata: Map<String,Value>,
    // Business request snapshots captured at the final numerical sample use.
    // This namespace cannot contribute native grants, proofs or ready rows.
    pub(crate) sample_metadata: Map<String,Value>,
    // Pure numerical response destinations, bound explicitly at startup. The
    // original typed declarations remain the only writer/grant authority.
    pub(super) output_destinations: std::collections::BTreeMap<String, NumericalOutputDestination>,
    pub(super) customized_metadata: Map<String,Value>,
    private_tail: bool,
    // Locator only. The strong scope and the numerical ProjectionBorrows live
    // on the original execution stack; this cannot prolong their lifetime.
    numerical_scope: Option<std::sync::Weak<NativeNumericalScope>>,
    // Count of overlap-deferred primary sample captures awaiting D2H
    // consumption in consume_request_result(N-1). Terminal projection take
    // waits until this reaches 0 so Host output grants remain open for copy.
    pending_overlap_samples: usize,
    dependencies: Vec<omni_flow_data_flow_v2::memory::ComputeDependency>,
}
impl ForwardLedger {
    /// Actual retained numerical references, independent of input tensor
    /// materialization. The original terminal cannot take the projection until
    /// its paired numerical boundary restores (when required) and clears them.
    pub(crate) fn has_terminal_numerical_projection(&self)->bool {self.terminal_layout.is_some() || self.pending_overlap_samples > 0}
    pub(super) fn increment_pending_overlap_sample(&mut self) {self.pending_overlap_samples = self.pending_overlap_samples.saturating_add(1);}
    pub(super) fn decrement_pending_overlap_sample(&mut self) {self.pending_overlap_samples = self.pending_overlap_samples.saturating_sub(1);}
    pub(super) fn has_pending_overlap_samples(&self) -> bool {self.pending_overlap_samples > 0}
    pub(super) fn pending_overlap_sample_count(&self) -> usize {self.pending_overlap_samples}
    pub(super) fn clear_terminal_layout(&mut self)->(Option<(NativeNumericalLayout,NumericalStateSlots)>, Option<checkpoint::DeviceCheckpointRing>) {
        let layout = self.terminal_layout.take();
        let mut ring = self.device_checkpoint_ring.take();
        if let (Some((ref layout_ref, _)), Some(ref mut ring_ref)) = (&layout, &mut ring) {
            ring_ref.release_to_layout(layout_ref);
            return (layout, None);
        }
        (layout, ring)
    }

    fn clip_terminal_output(&mut self,end:usize,held:bool,page_size:usize)->NativeResult<()> {
        if held {
            if self.output_metadata.contains_key("native_held_end") {
                self.output_metadata.insert("native_held_end".into(),json!(end));
            }
        }
        if !self.output_metadata.contains_key("native_sequence_producer") {return Ok(());}
        let count=|name:&str|self.output_metadata.get(name).and_then(Value::as_u64)
            .and_then(|n|usize::try_from(n).ok()).ok_or_else(||DataFlowError::Metadata(format!("terminal tail lacks {name}")));
        let start=count("native_sequence_start")?;
        let end=end.min(count("native_sequence_end")?);
        if end<=start {
            for key in ["native_sequence_producer","native_sequence_slots","native_sequence_start","native_sequence_end"] {self.output_metadata.remove(key);}
            self.private_tail=false;
            return Ok(());
        }
        if page_size==0 {return Err(DataFlowError::Metadata("terminal tail lacks original page size".into()));}
        let pages=end/page_size+usize::from(end%page_size!=0)-start/page_size;
        let slots=self.output_metadata.get_mut("native_sequence_slots").and_then(Value::as_array_mut)
            .ok_or_else(||DataFlowError::Metadata("terminal tail lacks original slots".into()))?;
        if pages>slots.len() {return Err(DataFlowError::Metadata("terminal tail exceeds retained slot projection".into()));}
        slots.truncate(pages);
        self.output_metadata.insert("native_sequence_end".into(),json!(end));
        self.private_tail=true;
        Ok(())
    }

    /// Response projection only: the controller's original ProducerGuard seals
    /// these parents privately after their page-publication children complete.
    fn retain_terminal_private_producers(
        &mut self,
        session_hold: bool,
        rank: Option<u32>,
        producers: impl Iterator<Item = NativeResult<String>>,
    ) -> NativeResult<()> {
        if session_hold || self.private_tail || rank != Some(0) {
            return Ok(());
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut tickets = Vec::new();
        for producer in producers {
            let ticket = producer?;
            if seen.insert(ticket.clone()) {
                tickets.push(ticket);
            }
        }
        if !tickets.is_empty() {
            self.output_metadata.insert("native_private_producers".into(), json!(tickets));
        }
        Ok(())
    }

    /// Record tickets of non-held publication-context writers that were already
    /// physically drained and closed on this worker during terminal completion,
    /// inside the ledger's output projection so `replace_ledger_resource_output`
    /// forwards them to the controller.
    fn retain_terminal_retired_context_writers(
        &mut self,
        eligible: bool,
        rank: Option<u32>,
        producers: impl Iterator<Item = NativeResult<String>>,
    ) -> NativeResult<()> {
        if !eligible || rank != Some(0) {
            return Ok(());
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut tickets = Vec::new();
        for producer in producers {
            let ticket = producer?;
            if seen.insert(ticket.clone()) {
                tickets.push(ticket);
            }
        }
        if !tickets.is_empty() {
            self.output_metadata.insert("native_retired_context_writers".into(), json!(tickets));
        }
        Ok(())
    }

    pub(crate) fn record_context_published_slots(&mut self, slots: &[u32]) {
        if slots.is_empty() {
            return;
        }
        let entry = self
            .output_metadata
            .entry("native_context_published_slots")
            .or_insert_with(|| json!([]));
        if let Some(arr) = entry.as_array_mut() {
            for &slot in slots {
                arr.push(json!(slot));
            }
        }
    }

    /// Move only unsent response values through physical resource retirement.
    /// These DTOs retain no tensors, workers, receipts, grants or IO ownership.
    /// The original scheduler consumes incremental arrays after terminal drain,
    /// just as the engine request retained its output metadata after cleanup.
    pub(crate) fn take_output_projection(&mut self) -> Self {
        Self {
            output_metadata: std::mem::take(&mut self.output_metadata),
            sample_metadata: std::mem::take(&mut self.sample_metadata),
            output_destinations: std::mem::take(&mut self.output_destinations),
            customized_metadata: std::mem::take(&mut self.customized_metadata),
            ..Self::default()
        }
    }
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum CopyPhysical {Confirmed,Unconfirmed}
/// Completion truth comes from the original IO fence, independently of the
/// error category. A rejected preflight can be confirmed even for Protocol;
/// a missing accepted receipt can be unconfirmed even with no domain error.
pub(crate) struct CopyOutcome {
    pub(crate) result:Result<Value,Failure>,
    pub(crate) physical:CopyPhysical,
}
impl CopyOutcome {
    pub(crate) fn with_fence(result:NativeResult<Value>,confirmed:bool)->Self {
        Self{result:result.map_err(Failure::from),physical:if confirmed {CopyPhysical::Confirmed}else{CopyPhysical::Unconfirmed}}
    }
    pub(crate) fn confirmed(result:NativeResult<Value>)->Self {Self::with_fence(result,true)}
}
struct CopyReceipt {
    payload:omni_native_runtime::io::StateMutex<CopyPayload>,
    // Observer loss does not return a numerical projection while its accepted
    // copy is still using it. This is the SAME original receipt/borrow, not a
    // replacement lease. Unknown deliberately retains it on the original state.
}
#[derive(Default)]
struct CopyPayload {
    result: Option<Arc<CopyOutcome>>,
    abandoned_projection: Vec<ProjectionBorrow>,
    // An operation such as cold-history preparation mutates the SAME borrow
    // in its owned Future. Return it to the numerical stack only through this
    // exact receipt, after retaining its physical result.
    returned_projection: Option<ProjectionBorrow>,
    // Numerical copy_ may already be queued before its owned fence is polled.
    // Keep both source and destination tensors on this SAME original receipt.
    // Only a confirmed physical outcome can remove these references.
    numerical_sources: Vec<Py<PyAny>>,
}
impl CopyReceipt {
    fn retain_numerical_sources(&self, values: Vec<Py<PyAny>>) {
        self.payload.lock().numerical_sources.extend(values);
    }
    fn retain_abandoned_projection(
        &self,
        projection: ProjectionBorrow,
    ) -> Option<ProjectionBorrow> {
        let mut payload = self.payload.lock();
        if payload
            .result
            .as_ref()
            .is_some_and(|result| result.physical == CopyPhysical::Confirmed)
        {
            Some(projection)
        } else {
            payload.abandoned_projection.push(projection);
            None
        }
    }
    fn retain_result(&self, result: CopyOutcome) {
        self.retain_returned_result(result, None)
    }
    fn retain_returned_result(&self, result: CopyOutcome, projection: Option<ProjectionBorrow>) {
        let confirmed = result.physical == CopyPhysical::Confirmed;
        let (released, sources) = {
            let mut payload = self.payload.lock();
            payload.result = Some(Arc::new(result));
            payload.returned_projection = projection;
            if confirmed {
                (
                    std::mem::take(&mut payload.abandoned_projection),
                    std::mem::take(&mut payload.numerical_sources),
                )
            } else {
                (Vec::new(), Vec::new())
            }
        };
        // Returning a borrow notifies the original Registry. Tensor finalizers
        // and notification code must both run outside receipt/state locks.
        // Last numerical references leave before returning abandoned borrows:
        // borrow Drop can notify the original terminal waiter immediately.
        drop(sources);
        drop(released);
    }
}
/// Move guard for the existing projection while its native preparation is
/// awaiting. A panic/stopped producer retains it on the SAME receipt rather
/// than returning it before the physical outcome is known.
struct ProjectionOnCopy {projection:Option<ProjectionBorrow>,receipt:Arc<CopyReceipt>}
type ProjectionOperation=std::pin::Pin<Box<dyn std::future::Future<Output=(CopyOutcome,ProjectionOnCopy)>+Send>>;
impl ProjectionOnCopy {
    fn new(projection:ProjectionBorrow,receipt:Arc<CopyReceipt>)->Self {Self{projection:Some(projection),receipt}}
    fn projection(&mut self)->&mut ProjectionBorrow {self.projection.as_mut().expect("live owned-copy projection")}
    fn take(&mut self)->Option<ProjectionBorrow> {self.projection.take()}
}
impl Drop for ProjectionOnCopy {
    fn drop(&mut self) {
        if let Some(projection)=self.projection.take() {
            drop(self.receipt.retain_abandoned_projection(projection));
        }
    }
}
/// Stack-local pairing of preinstalled ORIGINAL copy receipts with numerical
/// submission and the later owned-future join. This is not another resource
/// ledger: each receipt is already mounted on its original request state.
struct ProjectionBatchAdmission {
    rows: Vec<(usize, Arc<PreparedRequestState>, Arc<CopyReceipt>)>,
    host: omni_native_runtime::task::ComputeHostToken,
    observation: omni_native_runtime::bindings::async_loop::NativeObservation,
    may_have_accepted_work: bool,
    completed: bool,
}
impl ProjectionBatchAdmission {
    fn numerical_submission_started(&mut self) {
        self.may_have_accepted_work = true;
    }
}
impl Drop for ProjectionBatchAdmission {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        // A Rust unwind or stopped construction after numerical submission
        // must not detach sources or return the original projection. Pending
        // without a producer is explicit Unknown, not an eternal idle wait.
        for (_, state, receipt) in &self.rows {
            if self.may_have_accepted_work {
                NativeForwardBatch::mark_copy_unconfirmed(
                    state,
                    "numerical copy pairing stopped before physical completion was observed",
                );
            } else {
                let removed = {
                    let mut resources = state.resources.lock();
                    if resources
                        .forward
                        .copy_receipt
                        .as_ref()
                        .is_some_and(|current| Arc::ptr_eq(current, receipt))
                    {
                        resources.forward.copy_receipt.take()
                    } else {
                        None
                    }
                };
                drop(removed);
            }
        }
        self.observation.observed();
    }
}
enum CopyUnknown {Observation(String),Domain(Arc<CopyOutcome>)}
impl CopyUnknown {
    fn diagnostic(&self)->String {match self {
        Self::Observation(reason)=>reason.clone(),
        Self::Domain(result)=>match &result.result {Err(error)=>error.diagnostic_owned(),Ok(_)=>"copy physical fence unavailable".into()},
    }}
}
impl ForwardLedger {
    /// Called by the SAME original control owner before releasing claims or
    /// acknowledging terminal work. Admission closure alone is not a fence.
    /// The original terminal owner calls only AFTER every real workspace,
    /// worker, activation and numerical stream fence succeeded. Drop the
    /// returned events outside its state lock; enqueue never proves a fence.
    pub(crate) fn take_dependencies_after_fence(&mut self)->PyResult<Vec<omni_flow_data_flow_v2::memory::ComputeDependency>> {
        self.take_dependencies_after_fence_owned().map_err(crate::client::error)
    }
    pub(crate) fn take_dependencies_after_fence_owned(&mut self)->NativeResult<Vec<omni_flow_data_flow_v2::memory::ComputeDependency>> {
        self.ensure_completion_confirmed_owned()?;
        for dependency in &mut self.dependencies {dependency.physical_fence_confirmed();}
        Ok(std::mem::take(&mut self.dependencies))
    }
    pub(crate) fn completion_unknown(&self) -> Option<String> {
        self.copy_unknown.as_ref().map(CopyUnknown::diagnostic).or_else(||self.copy_receipt.as_ref()
            .map(|_|"accepted compute copy was not observed".into()))
    }
    pub(crate) fn ensure_completion_confirmed(&self)->PyResult<()> {
        self.ensure_completion_confirmed_owned().map_err(crate::client::error)
    }
    pub(crate) fn ensure_completion_confirmed_owned(&self)->NativeResult<()> {
        self.ensure_completion_confirmed_failure().map_err(Failure::into_native)
    }
    /// Native terminal receipts retain the complete original failure graph;
    /// the policy marker supplies Unknown classification independently of the
    /// domain error. No Python exception is inspected or cached here.
    pub(crate) fn completion_failure_owned(&self)->Option<Failure> {
        let reason=self.completion_unknown()?;
        let result=match &self.copy_unknown {
            Some(CopyUnknown::Domain(result))=>Some(result.clone()),
            _=>self.copy_receipt.as_ref().and_then(|receipt|receipt.payload.lock().result.clone()),
        };
        let marker=Failure::from(DataFlowError::Quarantined(format!("native compute copy completion unconfirmed: {reason}")));
        Some(match result.as_ref().and_then(|result|result.result.as_ref().err()) {
            Some(original)=>Failure::Group("native compute copy completion unconfirmed",vec![original.clone(),marker]),
            None=>marker,
        })
    }
    pub(crate) fn ensure_completion_confirmed_failure(&self)->Result<(),Failure> {
        match self.completion_failure_owned() {Some(error)=>Err(error),None=>Ok(())}
    }
    /// The terminal's existing Registry notification loop waits for ordinary
    /// pending IO. Only sticky observation loss or an actually retained
    /// unconfirmed physical outcome stops that wait as Unknown.
    pub(crate) fn terminal_copy_failure_owned(&self)->Option<Failure> {
        if self.copy_unknown.is_some() {return self.completion_failure_owned();}
        let outcome=self.copy_receipt.as_ref()?.payload.lock().result.clone()?;
        if outcome.physical==CopyPhysical::Confirmed {return None;}
        let marker=Failure::from(DataFlowError::Quarantined("native compute copy physical completion unconfirmed".into()));
        Some(match &outcome.result {
            Err(original)=>Failure::Group("native compute copy completion unconfirmed",vec![original.clone(),marker]),
            Ok(_)=>marker,
        })
    }
}
#[derive(Clone)]
pub(crate) struct VerifyWrite {
    pub(crate) begin: usize,
    pub(crate) end: usize,
    pub(crate) selected: Vec<SelectedWrite>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase { Prepared, Bound, Accepted, LocalComplete, Done, Failed }
struct RequestRow {
    state: Arc<PreparedRequestState>,
    // Drop returns the exact projection to that state and notifies the original
    // Registry. It neither ACKs nor proves kernels/IO physically complete.
    _borrowed: Option<ProjectionBorrow>,
    workers: Vec<RequestWorker>,
    activations: Vec<crate::grant::NativeGrantBatch>,
    context: ComputeContext,
    begin: usize,
    count: usize,
    selected: Vec<SelectedWrite>,
    // All possible accepted terminal cursors must be captured before verifier
    // scratch is reused; this is original native metadata, never a Req ledger.
    checkpoint_points:Vec<usize>,
    accepted_path:Vec<usize>,
    failed: bool,
}
impl Drop for RequestRow {
    fn drop(&mut self) {
        let Some(projection)=self._borrowed.take() else {return;};
        let receipt=self.state.resources.lock().forward.copy_receipt.clone();
        let released=match receipt {
            Some(receipt)=>receipt.retain_abandoned_projection(projection),
            None=>Some(projection),
        };
        // Pending IO retains the exact borrow on its original receipt. On a
        // confirmed result it returns directly to the original terminal owner.
        drop(released);
    }
}
struct PublicationRow { request: usize, worker: usize, first: usize, stop: usize }
/// Model output coordinates/Tensors only. Original allocations/field writers,
/// source normalization and destination offsets are selected on the same typed
/// projection, never from an output resource dictionary supplied by Python.
pub(crate) struct NumericalSampleRow {
    pub(crate) request:usize,
    pub(crate) absolute_start:usize,
    pub(crate) count:usize,
    pub(crate) source_offset:usize,
    pub(crate) sources:Vec<(String,Py<PyAny>)>,
}
/// Coordinates and Tensor sources only. The group index selects an already
/// admitted OutputGroup; it never carries or replaces a resource authority.
pub(crate) struct NumericalGroupOutputRow {
    pub(crate) request: usize,
    pub(crate) group: usize,
    pub(crate) start: usize,
    pub(crate) count: usize,
    pub(crate) source_offset: usize,
    pub(crate) sources: Vec<(String, Py<PyAny>)>,
}
pub(crate) struct NumericalFeedbackRow {
    pub(crate) request:usize,
    pub(crate) values:Vec<(String,std::ops::Range<usize>,Py<PyAny>)>,
}

/// The Python object is a numerical invocation handle. The original native
/// state remains mounted on real resources if this observer is lost/cancelled.
#[pyclass(name="NativeForwardBatch")]
pub(crate) struct NativeForwardBatch {
    pid:u32,
    thread:std::thread::ThreadId,
    rows: Vec<RequestRow>,
    progress: omni_native_runtime::bindings::async_loop::NativeProgress,
    phase: Phase,
    verify_proposal: bool,
    kv_enabled: bool,
    publication: Vec<PublicationRow>,
    output: Vec<Value>,
    local_errors: Vec<String>,
}
impl Drop for NativeForwardBatch {
    fn drop(&mut self) {
        if self.pid!=std::process::id() {
            // Inherited projection/mapping destructors may acquire parent
            // mutexes. The parent owner alone remains responsible for them.
            std::mem::forget(std::mem::take(&mut self.rows));
            return;
        }
        if self.phase!=Phase::Done {
            for row in &self.rows {row.state.close_compute_admission();}
        }
    }
}

fn authority_changed_owned() -> DataFlowError {DataFlowError::Stale("prepared request authority/slot/position changed".into())}
fn authority_changed_detail(detail:impl std::fmt::Display)->DataFlowError {
    DataFlowError::Stale(format!("prepared request authority/slot/position changed: {detail}"))
}
fn native_invalid(message:impl Into<String>)->DataFlowError {DataFlowError::Invalid(message.into())}
fn native_operation(message:impl Into<String>)->DataFlowError {DataFlowError::OperationFailed(message.into())}
fn checked_end_owned(begin:usize,count:usize)->NativeResult<usize> {begin.checked_add(count).ok_or_else(authority_changed_owned)}
fn authority_changed() -> PyErr {
    PyRuntimeError::new_err("prepared request authority/slot/position changed")
}
fn checked_end(begin: usize, count: usize) -> PyResult<usize> {
    begin.checked_add(count).ok_or_else(authority_changed)
}
fn metadata_count(metadata:&Map<String,Value>,name:&str,default:usize)->PyResult<usize> {
    metadata_count_owned(metadata,name,default).map_err(crate::client::error)
}
fn metadata_count_owned(metadata:&Map<String,Value>,name:&str,default:usize)->NativeResult<usize> {
    match metadata.get(name) {
        None=>Ok(default),
        Some(value)=>value.as_u64().and_then(|value|usize::try_from(value).ok())
            .ok_or_else(||DataFlowError::Invalid(format!("{name} must be a nonnegative integer"))),
    }
}
pub(super) struct SharedStreamFence {
    state: parking_lot::Mutex<(Option<std::result::Result<(), String>>, Vec<std::task::Waker>)>,
}
impl SharedStreamFence {
    pub(super) fn spawn(
        fut: impl std::future::Future<Output = omni_flow_data_flow_v2::types::Result<()>> + Send + 'static,
    ) -> Arc<Self> {
        let shared = Arc::new(Self {
            state: parking_lot::Mutex::new((None, Vec::new())),
        });
        let target = shared.clone();
        let submitted = omni_native_runtime::task::submit_owned(async move {
            let outcome = fut.await.map_err(|error| error.to_string());
            let wakers = {
                let mut guard = target.state.lock();
                guard.0 = Some(outcome);
                std::mem::take(&mut guard.1)
            };
            for waker in wakers {
                waker.wake();
            }
        });
        if let Err(error) = submitted {
            let mut guard = shared.state.lock();
            guard.0 = Some(Err(format!("compute stream fence submission failed: {error}")));
        }
        shared
    }
    pub(super) fn wait(self: Arc<Self>) -> SharedStreamFenceWait {
        SharedStreamFenceWait { shared: self }
    }
}
pub(super) struct SharedStreamFenceWait {
    shared: Arc<SharedStreamFence>,
}
impl std::future::Future for SharedStreamFenceWait {
    type Output = omni_flow_data_flow_v2::types::Result<()>;
    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let mut guard = self.shared.state.lock();
        if let Some(result) = &guard.0 {
            return std::task::Poll::Ready(match result {
                Ok(()) => Ok(()),
                Err(msg) => Err(DataFlowError::Quarantined(msg.clone())),
            });
        }
        guard.1.push(cx.waker().clone());
        std::task::Poll::Pending
    }
}

fn projection_error(error: batch::ProjectionError) -> PyErr {
    match error {
        batch::ProjectionError::StateRetired => PyRuntimeError::new_err("prepared state writer has already been retired"),
        batch::ProjectionError::WriterRetired => PyRuntimeError::new_err("prepared request writer has already been retired"),
        _ => authority_changed(),
    }
}

/// Pure native preflight, including all original activation rows. The actual
/// binding methods repeat mutable owner checks, just as scalar methods do.
fn prepare(
    handles: Vec<Arc<PreparedRequestState>>,
    ranges: Vec<(usize,usize)>,
    engine_slots: Vec<Vec<u32>>,
    rank: u32,
    device: String,
    page_size: usize,
    verify_proposal: bool,
    kv_enabled: bool,
    progress:omni_native_runtime::bindings::async_loop::NativeProgress,
) -> PyResult<NativeForwardBatch> {
    prepare_native(handles,ranges,engine_slots,rank,device,page_size,verify_proposal,kv_enabled,progress).map_err(crate::client::error)
}
fn prepare_native(
    handles: Vec<Arc<PreparedRequestState>>,
    ranges: Vec<(usize,usize)>,
    engine_slots: Vec<Vec<u32>>,
    rank: u32,
    device: String,
    page_size: usize,
    verify_proposal: bool,
    kv_enabled: bool,
    progress:omni_native_runtime::bindings::async_loop::NativeProgress,
) -> NativeResult<NativeForwardBatch> {
    if page_size == 0 || handles.len()!=ranges.len() || handles.len()!=engine_slots.len() {
        return Err(authority_changed_detail(format!("batch shape page_size={page_size}, requests={}, ranges={}, slot_tables={}",handles.len(),ranges.len(),engine_slots.len())));
    }
    let mut identities=HashSet::new();
    if handles.iter().any(|state| !identities.insert(Arc::as_ptr(state) as usize)) {
        return Err(native_invalid("one native request cannot occur twice in a forward batch"));
    }
    let mut rows=Vec::with_capacity(handles.len());
    let mut worker_rows=Vec::with_capacity(handles.len());
    for ((state,(begin,count)),slots) in handles.into_iter().zip(ranges).zip(engine_slots) {
        if !progress.same_owner(&state.progress_owned()?) {return Err(native_invalid("native batch requests belong to different notification owners"));}
        let borrowed=state.borrow_owned()?;
        if !state.preparation_succeeded() {return Err(authority_changed_detail("request preparation has not succeeded"));}
        let (mut workers,activations,context)={
            let resources=state.resources.lock();
            (resources.workers.clone(),resources.activations.iter().map(|view|view.batch.clone()).collect::<Vec<_>>(),
             resources.context.ok_or_else(||authority_changed_detail("request compute context missing"))?)
        };
        // Preparation IO may finish in any order. Numerical span order is the
        // original typed plan declaration order, not task completion order.
        workers.sort_by_key(|worker| worker.plan_index);
        let expected_device = context.device_label();
        if context.rank!=rank || context.page_size!=page_size || device!=expected_device {
            return Err(authority_changed_detail(format!("compute context expected rank={}, device={}, page_size={}; actual rank={rank}, device={device}, page_size={page_size}",context.rank,expected_device,context.page_size)));
        }
        for activation in &activations {
            if activation.forward_recorded_native() {
                return Err(native_operation("activation fence already completed before forward"));
            }
        }
        let end=checked_end_owned(begin,count)?;
        let first=begin/page_size;
        let stop=if count==0 {first}else{end/page_size+usize::from(end%page_size!=0)};
        if kv_enabled && slots.len()!=stop.checked_sub(first).ok_or_else(authority_changed_owned)? {
            return Err(authority_changed_detail(format!("slot table coverage begin={begin}, count={count}, first_page={first}, stop_page={stop}, slots={}",slots.len())));
        }
        // These checks compare the CURRENT numerical table projection with
        // the original typed span, rather than comparing a cache with itself.
        let spans=workers.iter().map(|worker| {
            let start=first.max(worker.first);
            let span_stop=worker.first.checked_add(worker.slots.len()).ok_or_else(authority_changed_owned)?;
            let finish=stop.min(span_stop);
            let selected=if worker.publishable && start<finish {
                worker.slots.get(start-worker.first..finish-worker.first).ok_or_else(authority_changed_owned)?.to_vec()
            }else{Vec::new()};
            Ok(SpanProjection {first_page:worker.first,page_count:worker.slots.len(),
                slots:SlotSlice{first_page:start,slots:selected}, rank:context.rank,
                device:device.clone(), publishable:worker.publishable})
        }).collect::<NativeResult<Vec<_>>>()?;
        let mut workspace_tail_slots=Vec::new();
        if kv_enabled && verify_proposal {
            for worker in workers.iter().filter(|worker| worker.publishable) {
                if let Some(receipt) = worker.placements.as_ref() {
                    if let Some(comp) = receipt.components.first() {
                        if let Some(roles) = comp.slot_roles.as_ref() {
                            for (&slot, role) in comp.slots.iter().zip(roles.iter()) {
                                if role.as_str() == "workspace" {
                                    workspace_tail_slots.push(u32::try_from(slot).map_err(|_| authority_changed_owned())?);
                                }
                            }
                        }
                    }
                }
            }
        }
        if count!=0 && !verify_proposal {
            let stride=metadata_count_owned(&state.plan.metadata,"native_state_checkpoint_stride",0)?;
            if stride!=0 {
                use omni_flow_data_flow_v2::global_param::checkpoint::retention::RetentionPolicy;
                let policy:RetentionPolicy=serde_json::from_value(json!({"kind":"interval_checkpoints","stride":stride,"save_terminal":true}))
                    .map_err(|error|native_invalid(error.to_string()))?;
                let required=policy.capture_ends(u64::try_from(begin).map_err(|_|authority_changed_owned())?,
                    u64::try_from(end).map_err(|_|authority_changed_owned())?,false)?;
                if !required.is_empty() && required!=[u64::try_from(end).map_err(|_|authority_changed_owned())?] {
                    return Err(native_operation(format!("forward must stop at the required checkpoint boundary: begin={begin}, count={count}, end={end}, required={required:?}")));
                }
            }
        }
        worker_rows.push(WorkerRow{projection:RowProjection{begin,count:if kv_enabled {count}else{0},expected_end:state.accepted_end(),page_size,rank,
            device:device.clone(),engine_slots:SlotSlice{first_page:first,slots},spans,workspace_tail_slots},
            guards:workers.iter().map(|worker|worker.guard.clone()).collect()});
        rows.push(RequestRow{state,_borrowed:Some(borrowed),workers,activations,context,begin,count,selected:Vec::new(),checkpoint_points:Vec::new(),accepted_path:Vec::new(),failed:false});
    }
    let planned=batch::preflight_workers(worker_rows).map_err(|failure| match failure.error {
        batch::ProjectionError::StateRetired => native_operation("prepared state writer has already been retired"),
        batch::ProjectionError::WriterRetired => native_operation("prepared request writer has already been retired"),
        _ => {
            let row=&failure.rows[failure.row].projection;
            authority_changed_detail(format!("worker preflight row={}, error={:?}; {}",failure.row,failure.error,batch::projection_diagnostic(row)))
        },
    })?;
    for (row,planned) in rows.iter_mut().zip(planned.rows) {row.selected=planned.selected;}
    if omni_flow_llm_engine::generate::GenerateTrace::output_diagnostics_enabled() {
        omni_flow_llm_engine::generate::GenerateTrace::output_event("forward_prepared",json!({"kv_enabled":kv_enabled,"verify":verify_proposal,"rows":rows.iter().map(|r|json!({"begin":r.begin,"count":r.count,"workers":r.workers.len(),"selected":r.selected.len()})).collect::<Vec<_>>()}));
    }
    let output=rows.iter().map(|_|json!({"tail":false,"extra":{}})).collect();
    Ok(NativeForwardBatch{pid:std::process::id(),thread:std::thread::current().id(),rows,progress,phase:Phase::Prepared,verify_proposal,kv_enabled,publication:Vec::new(),output,local_errors:Vec::new()})
}

impl NativeForwardBatch {
    fn check_process_owned(&self)->NativeResult<()> {
        if self.pid!=std::process::id() {return Err(DataFlowError::Busy("native forward batch inherited across fork".into()));}
        Ok(())
    }
    fn check_host(&self)->PyResult<()> {
        if self.pid!=std::process::id() {return Err(PyRuntimeError::new_err("native forward batch inherited across fork"));}
        if self.thread!=std::thread::current().id() {return Err(PyRuntimeError::new_err("native forward batch belongs to another compute thread"));}
        let _host=self.progress.checked_compute_host()?;
        Ok(())
    }
    fn copy_unconfirmed(state:&PreparedRequestState,reason:String)->PyErr {
        Self::mark_copy_unconfirmed(state,&reason);
        omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
            format!("native compute copy completion unconfirmed: {reason}"))
    }
    fn mark_copy_unconfirmed(state:&PreparedRequestState,reason:&str) {
        {let mut resources=state.resources.lock();if resources.forward.copy_unknown.is_none() {resources.forward.copy_unknown=Some(CopyUnknown::Observation(reason.into()));}}
        state.close_compute_admission();
        state.notify_resources_changed_owned();
    }
    /// The MM body runs only on the existing owned native Future. This local
    /// wait observes its exact completion on a proven numerical host with GIL
    /// released. No IO Future is polled here or by a Python coroutine.
    fn join_copy<F>(&self,py:Python<'_>,state:Arc<PreparedRequestState>,future:F)->PyResult<Value>
    where F:std::future::Future<Output=CopyOutcome>+Send+'static {
        let (result,returned)=self.join_copy_receipt(py,state,move |_|async move {(future.await,None)})?;
        debug_assert!(returned.is_none(),"ordinary copy cannot return a moved request projection");
        result.map_err(Failure::into_python)
    }
    fn join_copy_receipt<F>(&self,py:Python<'_>,state:Arc<PreparedRequestState>,make:impl FnOnce(Arc<CopyReceipt>)->F)
        ->PyResult<(Result<Value,Failure>,Option<ProjectionBorrow>)>
    where F:std::future::Future<Output=(CopyOutcome,Option<ProjectionBorrow>)>+Send+'static {
        self.check_host()?;
        Self::join_copy_receipt_on_progress(py,state,&self.progress,make)
    }
    fn join_copy_receipt_on_progress<F>(py:Python<'_>,state:Arc<PreparedRequestState>,progress:&omni_native_runtime::bindings::async_loop::NativeProgress,
        make:impl FnOnce(Arc<CopyReceipt>)->F)->PyResult<(Result<Value,Failure>,Option<ProjectionBorrow>)>
    where F:std::future::Future<Output=(CopyOutcome,Option<ProjectionBorrow>)>+Send+'static {
        let host=progress.checked_compute_host()?;
        // Reserve notification before accepting work. Rejection here has not
        // started IO and does not create an unconfirmed completion.
        let observation=progress.observe().map_err(PyRuntimeError::new_err)?;
        let receipt=Arc::new(CopyReceipt{payload:omni_native_runtime::io::StateMutex::new(CopyPayload::default())});
        {
            let mut resources=state.resources.lock();
            resources.forward.ensure_completion_confirmed()?;
            resources.forward.copy_receipt=Some(receipt.clone());
        }
        let retained=receipt.clone();
        let owner=state.clone();
        let notify=observation.clone();
        // Factory is local native construction only. A moved projection must
        // enter ProjectionOnCopy BEFORE the Future's first poll/admission.
        let future=make(receipt.clone());
        let submitted=omni_native_runtime::task::submit_owned(async move {
            // This Arc is the original request state; pending work cannot be
            // detached from its real Registry/resource anchors by observer loss.
            let (mut result,returned)=future.await;
            if let Err(failure)=&result.result {
                if let Err(policy)=failure.native_only() {
                    result=CopyOutcome::with_fence(Err(policy),false);
                }
            }
            retained.retain_returned_result(result,returned);
            owner.notify_resources_changed_owned();
            // The domain payload is already retained above. The Promise only
            // reports notification delivery; it is not the resource completion.
            notify.signal()
        });
        let pending=match submitted {
            Ok(pending)=>pending,
            Err(error)=>{
                // Task::submit_to rejects only before queue insertion/first
                // poll. This Future accepted no IO. Original worker-staged
                // copies (if any) still belong to its terminal drain; do not
                // manufacture an unconfirmed copy receipt for unstarted work.
                let removed={
                    let mut resources=state.resources.lock();
                    if resources.forward.copy_receipt.as_ref().is_some_and(|current|Arc::ptr_eq(current,&receipt)) {
                        resources.forward.copy_receipt.take()
                    }else{None}
                };
                drop(removed);
                observation.observed();
                state.close_compute_admission();
                return Err(crate::client::error(DataFlowError::Busy(format!("native compute copy was not submitted: {error}"))));
            }
        };
        let observed=py.without_gil(||host.observe(pending));
        observation.observed();
        match observed {
            Ok(Some(Ok(())))=>{
                // Read the exact original native result under the same state
                // lock. A physical Unknown keeps BOTH the receipt and its typed
                // native error there; no Python exception/traceback is cached.
                let consumed={
                    let mut resources=state.resources.lock();
                    if resources.forward.copy_receipt.as_ref().is_some_and(|current|Arc::ptr_eq(current,&receipt)) {
                        let result=receipt.payload.lock().result.clone();
                        match result {
                            Some(result) if result.physical==CopyPhysical::Unconfirmed=>{
                                resources.forward.copy_unknown=Some(CopyUnknown::Domain(result.clone()));
                                Some((result,None,None))
                            },
                            Some(result)=>{
                                let returned={
                                    let mut payload=receipt.payload.lock();
                                    payload.result.take();
                                    payload.returned_projection.take()
                                };
                                Some((result,resources.forward.copy_receipt.take(),returned))
                            },
                            None=>None,
                        }
                    }else{None}
                };
                let Some((result,removed,returned))=consumed else {
                    return Err(Self::copy_unconfirmed(&state,"native copy receipt identity/result unavailable".into()));
                };
                if removed.is_none() {
                    state.close_compute_admission();
                    return Err(omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                        format!("native compute copy physical completion unconfirmed: {}",
                            result.result.as_ref().err().map(Failure::diagnostic_owned).unwrap_or_else(||"physical fence unavailable".into()))));
                }
                drop(removed);
                let result=match Arc::try_unwrap(result) {
                    Ok(result)=>result.result,
                    Err(result)=>match &result.result {
                        Ok(value)=>Ok(value.clone()),
                        Err(error)=>Err(error.clone()),
                    },
                };
                Ok((result,returned))
            },
            Ok(Some(Err(error)))=>Err(Self::copy_unconfirmed(&state,error)),
            Ok(None)=>Err(Self::copy_unconfirmed(&state,"native copy producer stopped".into())),
            Err(error)=>Err(Self::copy_unconfirmed(&state,error.into())),
        }
    }
    fn prepare_history_inputs(&mut self,py:Python<'_>,names:&[String])->PyResult<()> {
        self.check_host()?;
        if self.phase!=Phase::Bound || names.iter().any(String::is_empty)
            || names.iter().collect::<HashSet<_>>().len()!=names.len() {
            return Err(PyValueError::new_err("history preparation requires a bound batch and distinct input schema fields"));
        }
        let ranges=self.rows.iter().map(|row| {
            let stop=checked_end(row.begin,row.count)?.min(row.state.plan.prefill_len);
            Ok(row.begin.min(stop)..stop)
        }).collect::<PyResult<Vec<_>>>()?;
        let indices=self.rows.iter().enumerate().filter_map(|(index,row)|(!row.failed && !ranges[index].is_empty()).then_some(index)).collect::<Vec<_>>();
        if indices.is_empty(){return Ok(());}
        let admitted=self.preinstall_projection_batch(indices)?;
        let failures=self.join_preinstalled_projection_outcomes(py,admitted,|index,mut moved| {
            let names=names.to_vec();let range=ranges[index].clone();
            Box::pin(async move {
                let outcome=moved.projection().prepare_history_owned(&names,range).await;
                (CopyOutcome{result:outcome.result.map(|()|Value::Null),
                    physical:if outcome.physical_confirmed {CopyPhysical::Confirmed}else{CopyPhysical::Unconfirmed}},moved)
            })
        })?;
        self.mark_settled_input_rows(failures)
    }
    /// Preserve the original failure on the original Entry only after its own
    /// receipt proves completion. Atomic-group propagation uses that same
    /// owner's identity, never a Python tag or a second group registry.
    fn mark_settled_input_rows(&mut self,failures:Vec<(usize,Failure)>)->PyResult<()> {
        if failures.is_empty(){return Ok(());}
        let groups=self.rows.iter().map(|row|row.state.atomic_group().map_err(crate::client::error))
            .collect::<PyResult<Vec<_>>>()?;
        let mut affected=std::collections::BTreeMap::<usize,Vec<Failure>>::new();
        for (index,failure) in failures {
            let group=groups.get(index).ok_or_else(authority_changed)?;
            failure.native_only().map_err(crate::client::error)?;
            for candidate in 0..self.rows.len() {
                if candidate==index || (group.is_some() && &groups[candidate]==group) {
                    affected.entry(candidate).or_default().push(failure.clone());
                }
            }
        }
        for (index,failures) in affected {
            let row=&mut self.rows[index];
            if row.failed {continue;}
            let failure=Failure::combine("selected input preparation failed",failures,false)
                .expect_err("nonempty original row failures");
            row.state.record_settled_input_failure(&failure).map_err(crate::client::error)?;
            row.state.close_compute_admission();row.failed=true;
        }
        Ok(())
    }
    /// Shared original-receipt plumbing for typed history, sample and feedback
    /// operations. Factories are local Rust Future construction only, never
    /// Python callbacks/IO or another dispatcher. One cohort observation joins
    /// all rows while keeping each original request's physical outcome separate.
    fn preinstall_projection_batch(
        &self,
        indices: Vec<usize>,
    ) -> PyResult<ProjectionBatchAdmission> {
        self.check_host()?;
        if !matches!(self.phase, Phase::Bound | Phase::Accepted) {
            return Err(authority_changed());
        }
        let host = self.progress.checked_compute_host()?;
        // Validate every selected row before notification/receipt admission.
        let mut seen = HashSet::new();
        for index in &indices {
            if !seen.insert(*index) {
                return Err(authority_changed());
            }
            let row = self.rows.get(*index).ok_or_else(authority_changed)?;
            if row._borrowed.is_none() {
                return Err(authority_changed());
            }
            row.state
                .resources
                .lock()
                .forward
                .ensure_completion_confirmed()?;
        }
        let observation = self.progress.observe().map_err(PyRuntimeError::new_err)?;
        let rows = indices
            .into_iter()
            .map(|index| {
                let receipt = Arc::new(CopyReceipt {
                    payload: omni_native_runtime::io::StateMutex::new(CopyPayload::default()),
                });
                let state = self.rows[index].state.clone();
                state.resources.lock().forward.copy_receipt = Some(receipt.clone());
                (index, state, receipt)
            })
            .collect();
        Ok(ProjectionBatchAdmission {
            rows,
            host,
            observation,
            may_have_accepted_work: false,
            completed: false,
        })
    }
    fn join_projection_batch(
        &mut self,
        py: Python<'_>,
        indices: Vec<usize>,
        failure_message: &'static str,
        make: impl FnMut(usize, ProjectionOnCopy) -> ProjectionOperation,
    ) -> PyResult<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let admitted = self.preinstall_projection_batch(indices)?;
        self.join_preinstalled_projection_batch(py, admitted, failure_message, make)
    }
    /// For numerical copies, preinstallation precedes the synchronous copy_
    /// calls on the actual compute host. For ordinary IO the operation factory
    /// still constructs unpolled Futures only. Both use the same receipt join.
    fn join_preinstalled_projection_batch(
        &mut self, py:Python<'_>, admitted:ProjectionBatchAdmission,
        failure_message:&'static str,
        make:impl FnMut(usize,ProjectionOnCopy)->ProjectionOperation,
    )->PyResult<()> {
        let failures=self.join_preinstalled_projection_outcomes(py,admitted,make)?;
        Failure::combine(failure_message,failures.into_iter().map(|(_,failure)|failure).collect(),false)
            .map_err(Failure::into_python)
    }
    /// Return only physically confirmed row failures. Observation loss, pending
    /// receipt or failed physical fence keeps the original receipt and fails
    /// the whole batch. Callers cannot manufacture a settled classification.
    fn join_preinstalled_projection_outcomes(
        &mut self, py:Python<'_>, mut admitted:ProjectionBatchAdmission,
        mut make:impl FnMut(usize,ProjectionOnCopy)->ProjectionOperation,
    )->PyResult<Vec<(usize,Failure)>> {
        let receipts = admitted
            .rows
            .iter()
            .map(|(index, _, receipt)| (*index, receipt.clone()))
            .collect::<Vec<_>>();
        type Work = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;
        let work = receipts
            .iter()
            .map(|(index, receipt)| {
                let row = &mut self.rows[*index];
                let receipt = receipt.clone();
                let state = row.state.clone();
                let moved = ProjectionOnCopy::new(
                    row._borrowed.take().expect("preflighted native projection"),
                    receipt.clone(),
                );
                let operation = make(*index, moved);
                Box::pin(async move {
                    let (mut result, mut moved) = operation.await;
                    if let Err(failure) = &result.result {
                        if let Err(policy) = failure.native_only() {
                            result = CopyOutcome::with_fence(Err(policy), false);
                        }
                    }
                    receipt.retain_returned_result(result, moved.take());
                    state.notify_resources_changed_owned();
                }) as Work
            })
            .collect::<Vec<_>>();
        let notify = admitted.observation.clone();
        let submitted = omni_native_runtime::task::submit_owned(async move {
            let _ = omni_native_runtime::task::collect_bounded(
                work,
                std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap(),
            )
            .await;
            notify.signal()
        });
        let pending = match submitted {
            Ok(pending) => {
                // From this point even an unwind must preserve the mounted
                // original receipts: native Futures may already be polling.
                admitted.may_have_accepted_work = true;
                pending
            }
            Err(error) => {
                // Ordinary operation Futures were rejected before first poll.
                // A paired numerical copy may ALREADY have been submitted on
                // the compute thread: keep its original receipts/sources and
                // mark Unknown through the admission guard in that case.
                if !admitted.may_have_accepted_work {
                    for (index, receipt) in &receipts {
                        let row = &self.rows[*index];
                        let removed = {
                            let mut resources = row.state.resources.lock();
                            if resources
                                .forward
                                .copy_receipt
                                .as_ref()
                                .is_some_and(|current| Arc::ptr_eq(current, receipt))
                            {
                                resources.forward.copy_receipt.take()
                            } else {
                                None
                            }
                        };
                        drop(removed);
                        row.state.close_compute_admission();
                    }
                    admitted.observation.observed();
                    admitted.completed = true;
                }
                self.phase = Phase::Failed;
                if admitted.may_have_accepted_work {
                    return Err(omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                        format!("numerical copies were submitted but their native fence join was rejected: {error}")));
                }
                return Err(crate::client::error(DataFlowError::Busy(format!(
                    "native projection IO batch was not submitted: {error}"
                ))));
            }
        };
        let observed = py.without_gil(|| admitted.host.observe(pending));
        admitted.observation.observed();
        if !matches!(&observed, Ok(Some(Ok(())))) {
            let reason = match observed {
                Ok(Some(Err(error))) => error,
                Ok(None) => "native projection IO batch producer stopped".into(),
                Err(error) => error.into(),
                _ => unreachable!(),
            };
            for row in &self.rows {
                Self::mark_copy_unconfirmed(&row.state, &reason);
            }
            self.phase = Phase::Failed;
            admitted.completed = true;
            return Err(
                omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                    reason,
                ),
            );
        }
        let mut failures = Vec::new();
        let mut unknown = false;
        for (index, receipt) in &receipts {
            let row = &mut self.rows[*index];
            let retained = {
                let mut resources = row.state.resources.lock();
                if resources
                    .forward
                    .copy_receipt
                    .as_ref()
                    .is_none_or(|current| !Arc::ptr_eq(current, receipt))
                {
                    None
                } else {
                    let mut payload = receipt.payload.lock();
                    match payload.result.clone() {
                        Some(result) if result.physical == CopyPhysical::Confirmed => {
                            payload.result.take();
                            Some((
                                result,
                                payload.returned_projection.take(),
                                resources.forward.copy_receipt.take(),
                            ))
                        }
                        Some(result) => {
                            resources.forward.copy_unknown =
                                Some(CopyUnknown::Domain(result.clone()));
                            Some((result, None, None))
                        }
                        None => None,
                    }
                }
            };
            match retained {
                Some((result, Some(borrowed), Some(removed))) => {
                    row._borrowed = Some(borrowed);
                    drop(removed);
                    if let Err(failure) = &result.result {
                        failures.push((*index,failure.clone()));
                    }
                }
                _ => {
                    unknown = true;
                    Self::mark_copy_unconfirmed(
                        &row.state,
                        "projection IO receipt/physical outcome unavailable",
                    );
                }
            }
        }
        admitted.completed = true;
        if unknown {
            self.phase = Phase::Failed;
            return Err(
                omni_native_runtime::bindings::adapters::zmq_rpc::NativeRpcUnconfirmed::new_err(
                    "native projection IO batch physical completion unconfirmed",
                ),
            );
        }
        Ok(failures)
    }
    fn capture_sample_rows(
        &mut self,
        py: Python<'_>,
        stream: Option<u64>,
        rows: Vec<NumericalSampleRow>,
    ) -> PyResult<()> {
        self.capture_paired_output_rows(
            py,
            stream,
            rows.into_iter().map(|row| (row, None)).collect(),
        )
    }
    /// A single selected group per request uses the same original numerical
    /// copy receipt and physical join as primary output. A subsequent group
    /// must finish this receipt first, preserving shared-cap exclusion.
    pub(crate) fn capture_group_rows(
        &mut self,
        py: Python<'_>,
        stream: Option<u64>,
        rows: Vec<NumericalGroupOutputRow>,
    ) -> PyResult<()> {
        // Group identity and source duplication are checked for the complete
        // cohort before mounting receipts or running numerical conversion.
        for row in &rows {
            let original = self.rows.get(row.request).ok_or_else(authority_changed)?;
            let group = original
                .state
                .plan
                .outputs
                .get(row.group)
                .ok_or_else(authority_changed)?;
            if group.name == "primary" || group.name == "state_checkpoint" {
                return Err(PyValueError::new_err(
                    "independent output ABI requires an independently declared output group",
                ));
            }
            if row.sources.is_empty()
                || row
                    .sources
                    .iter()
                    .map(|(name, _)| name)
                    .collect::<HashSet<_>>()
                    .len()
                    != row.sources.len()
                || row
                    .sources
                    .iter()
                    .any(|(name, _)| !group.names.contains(name))
            {
                return Err(PyValueError::new_err(
                    "independent output source repeats or is outside its admitted group",
                ));
            }
        }
        self.capture_paired_output_rows(
            py,
            stream,
            rows.into_iter()
                .map(|row| {
                    (
                        NumericalSampleRow {
                            request: row.request,
                            absolute_start: row.start,
                            count: row.count,
                            source_offset: row.source_offset,
                            sources: row.sources,
                        },
                        Some(row.group),
                    )
                })
                .collect(),
        )
    }
    fn capture_paired_output_rows(
        &mut self,
        py: Python<'_>,
        stream: Option<u64>,
        rows: Vec<(NumericalSampleRow, Option<usize>)>,
    ) -> PyResult<()> {
        self.check_host()?;
        let mut seen = HashSet::new();
        // All source coordinate/stream coverage precedes numerical conversion,
        // original grant reservation or any accepted copy operation.
        for (input, _) in &rows {
            let row = self.rows.get(input.request).ok_or_else(authority_changed)?;
            if !seen.insert(input.request)
                || row.context.host != stream.is_none()
                || row.context.stream != stream.unwrap_or(0)
                || row._borrowed.is_none()
            {
                return Err(authority_changed());
            }
            row.state
                .resources
                .lock()
                .forward
                .ensure_completion_confirmed()?;
        }
        let indices = rows
            .iter()
            .filter(|(row, _)| row.count != 0)
            .map(|(row, _)| row.request)
            .collect::<Vec<_>>();
        if indices.is_empty() {
            return Ok(());
        }
        let mut admitted = self.preinstall_projection_batch(indices)?;
        let receipts = admitted
            .rows
            .iter()
            .map(|(index, _, receipt)| (*index, receipt.clone()))
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut prepared = std::collections::BTreeMap::new();
        let mut diagnostics = std::collections::BTreeMap::new();
        let mut stream_contexts = std::collections::BTreeSet::new();
        for (input, group) in rows {
            if input.count == 0 {
                continue;
            }
            let index = input.request;
            let receipt = receipts[&index].clone();
            receipt.retain_numerical_sources(
                input
                    .sources
                    .iter()
                    .map(|(_, source)| source.clone_ref(py))
                    .collect(),
            );
            admitted.numerical_submission_started();
            let row = &mut self.rows[index];
            let projection = row
                ._borrowed
                .as_mut()
                .ok_or_else(authority_changed)?
                .projection();
            let write = match group {
                Some(group) => projection.capture_output_group_owned(
                    py,
                    row.context.rank,
                    group,
                    input.absolute_start,
                    input.count,
                    input.source_offset,
                    input.sources,
                    false,
                    stream,
                    &mut |source| receipt.retain_numerical_sources(vec![source]),
                ),
                None => projection.capture_sample_owned(
                    py,
                    row.context.rank,
                    input.absolute_start,
                    input.count,
                    input.source_offset,
                    input.sources,
                    stream,
                    &mut |source| receipt.retain_numerical_sources(vec![source]),
                ),
            };
            let diagnostic = write.as_ref().err().map(ToString::to_string);
            if let Ok(write) = write {
                prepared.insert(index, write);
            }
            if !row.context.host {
                stream_contexts.insert((row.context.ordinal, row.context.stream));
            }
            let failed = diagnostic.is_some();
            diagnostics.insert(index, (row.context, diagnostic));
            if failed {
                break;
            }
        }
        // Conversion is numerical work, so even a failed later field must
        // retain sources and reach its actual stream fence before return.
        // Record once per unique (ordinal, stream) in the batch after all
        // numerical conversions are enqueued on that stream.
        let mut stream_fences = std::collections::BTreeMap::new();
        for (ordinal, stream_id) in stream_contexts {
            let fence = py.without_gil(|| {
                omni_flow_data_flow_v2::memory::record_compute_wait(ordinal, stream_id)
            });
            let shared = match fence {
                Ok(fut) => Ok(SharedStreamFence::spawn(fut)),
                Err(error) => Err(error.to_string()),
            };
            stream_fences.insert((ordinal, stream_id), shared);
        }
        self.join_preinstalled_projection_batch(
            py,
            admitted,
            "native sample output batch failed",
            |index, mut moved| {
                let write = prepared.remove(&index);
                let (ctx, diagnostic) = diagnostics.remove(&index).unwrap_or((
                    ComputeContext::host_stub(1),
                    None,
                ));
                let fence_rx = if ctx.host {
                    None
                } else {
                    stream_fences.get(&(ctx.ordinal, ctx.stream)).cloned()
                };
                Box::pin(async move {
                    let fence = match fence_rx {
                        Some(Ok(shared)) => shared.wait().await,
                        Some(Err(msg)) => Err(DataFlowError::Quarantined(msg)),
                        None => Ok(()),
                    };
                    let mut confirmed = fence.is_ok();
                    let mut errors = Vec::new();
                    if let Err(error) = fence {
                        errors.push(Failure::from(error));
                    }
                    if let Some(error) = diagnostic {
                        errors.push(Failure::from(DataFlowError::OperationFailed(error)));
                    }
                    if confirmed {
                        if let Some(write) = write {
                            let (result, physical) = write.run_outcome().await;
                            confirmed &= physical;
                            match result {
                                Ok(completion) if physical => {
                                    if let Err(error) = moved
                                        .projection()
                                        .projection()
                                        .complete_sample_owned(completion)
                                    {
                                        errors.push(Failure::from(error));
                                    }
                                }
                                Ok(_) => errors.push(Failure::from(DataFlowError::Quarantined(
                                    "sample write has no confirmed physical fence".into(),
                                ))),
                                Err(error) => errors.push(error),
                            }
                        }
                    }
                    (
                        CopyOutcome {
                            result: Failure::combine(
                                "sample conversion/capture failed",
                                errors,
                                false,
                            )
                            .map(|()| Value::Null),
                            physical: if confirmed {
                                CopyPhysical::Confirmed
                            } else {
                                CopyPhysical::Unconfirmed
                            },
                        },
                        moved,
                    )
                })
            },
        )
        // Local ready lives only in the same projection. The original native
        // TP/RPC agreement precedes notification/output DTO consumption.
    }
    fn restore_feedback_rows(&mut self,py:Python<'_>,stream:Option<u64>,rows:Vec<NumericalFeedbackRow>)->PyResult<()> {
        self.check_host()?;
        let mut seen=HashSet::new();
        for input in &rows {
            let row=self.rows.get(input.request).ok_or_else(authority_changed)?;
            if !seen.insert(input.request) || row.context.host!=stream.is_none() || row.context.stream!=stream.unwrap_or(0)
                || row._borrowed.is_none() {return Err(authority_changed());}
            row.state.resources.lock().forward.ensure_completion_confirmed()?;
        }
        let mut prepared=std::collections::BTreeMap::new();
        for input in rows {
            if input.values.is_empty() {continue;}
            let row=&mut self.rows[input.request];
            let copies=row._borrowed.as_mut().ok_or_else(authority_changed)?.projection()
                .prepare_feedback_owned(py,input.values,stream)?;
            prepared.insert(input.request,copies);
        }
        let indices=prepared.keys().copied().collect();
        self.join_projection_batch(py,indices,"native sample feedback restore failed",|index,moved| {
            let copies=prepared.remove(&index).expect("preflighted native feedback copies");
            Box::pin(async move {
                // Preserve the original capability order; aliases have one
                // shared grant reservation established before any IO starts.
                let mut failures=Vec::new();let mut confirmed=true;
                for copy in copies {
                    let (result,physical)=copy.run_outcome().await;confirmed &= physical;
                    if let Err(error)=result {failures.push(error);}
                }
                let result=Failure::combine("native feedback copy/drain failed",failures,false).map(|()|Value::Null);
                (CopyOutcome{result,physical:if confirmed {CopyPhysical::Confirmed}else{CopyPhysical::Unconfirmed}},moved)
            })
        })
    }
    fn enqueue_stream_dependency(&self,state:&Arc<PreparedRequestState>,source:u64,target:u64)->PyResult<()> {
        self.check_host()?;
        self.enqueue_stream_dependency_owned(state,source,target).map_err(Failure::into_python)
    }
    /// Same-ledger native operation, also usable by the numerical frame's
    /// unwind guard. There is no Python error, callback or GIL access here.
    fn enqueue_stream_dependency_owned(&self,state:&Arc<PreparedRequestState>,source:u64,target:u64)->Result<(),Failure> {
        let context=state.resources.lock().context.ok_or_else(||Failure::from(DataFlowError::Stale("compute context disappeared".into())))?;
        if context.host {return Err(Failure::from(DataFlowError::Invalid("CPU computation cannot enqueue a CUDA stream dependency".into())));}
        let dependency=omni_flow_data_flow_v2::memory::prepare_compute_dependency(context.ordinal,source,target)
            .map_err(Failure::from)?;
        // Register on the original state before either driver submission. A
        // failed wait still leaves the accepted source record represented.
        let (result,unused)={
            let mut resources=state.resources.lock();
            resources.forward.ensure_completion_confirmed_failure()?;
            resources.forward.dependencies.push(dependency);
            let dependency=resources.forward.dependencies.last_mut().expect("registered dependency");
            let result=dependency.enqueue().map_err(Failure::from);
            let submitted=dependency.submission_started();
            if let Err(error)=&result {
                if submitted && resources.forward.copy_unknown.is_none() {
                    resources.forward.copy_unknown=Some(CopyUnknown::Domain(Arc::new(CopyOutcome {
                        result:Err(error.clone()),physical:CopyPhysical::Unconfirmed,
                    })));
                }
            }
            let unused=if result.is_err() && !submitted {resources.forward.dependencies.pop()}else{None};
            (result,unused)
        };
        drop(unused);
        if result.is_err() {state.notify_resources_changed_owned();}
        result
    }
    fn numerical_state(&self,request:&NativePreparedRequest)->PyResult<Arc<PreparedRequestState>> {
        self.check_host()?;
        if !matches!(self.phase,Phase::Bound|Phase::Accepted) {
            return Err(PyRuntimeError::new_err("numerical resource projection requires its active batch borrow"));
        }
        self.rows.iter().find(|row|Arc::ptr_eq(&row.state,&request.state)).map(|row|row.state.clone())
            .ok_or_else(||PyValueError::new_err("numerical request belongs to another forward batch"))
    }
    fn bind(&mut self,stream:Option<u64>, owners:Vec<Vec<Option<Py<PyAny>>>>) -> PyResult<()> {
        self.check_host()?;
        self.bind_native(stream,owners).map_err(crate::client::error)
    }
    fn bind_native(&mut self, stream:Option<u64>, owners:Vec<Vec<Option<Py<PyAny>>>>) -> NativeResult<()> {
        self.check_process_owned()?;
        if self.phase!=Phase::Prepared || owners.len()!=self.rows.len() {
            return Err(native_operation("native forward batch is not prepared"));
        }
        // Validate the complete numerical stream/owner projection before any
        // original grant or guard can be mutated. zip must never truncate an
        // activation list and leave a row partially unbound without an error.
        for (row,owners) in self.rows.iter().zip(&owners) {
            if owners.len()!=row.activations.len() {return Err(authority_changed_detail(format!("activation owner coverage expected={}, actual={}",row.activations.len(),owners.len())));}
            if row.context.host!=stream.is_none() || stream.unwrap_or(0)!=row.context.stream {
                return Err(authority_changed_detail(format!("compute stream expected host={}, stream={}; actual host={}, stream={}",row.context.host,row.context.stream,stream.is_none(),stream.unwrap_or(0))));
            }
            for activation in &row.activations {
                activation.preflight_forward_bind_owned(stream)?;
            }
            if row.count!=0 && self.kv_enabled {
                for worker in &row.workers {
                    worker.guard.preflight_stream_owned(stream.unwrap_or(0))?;
                }
            }
        }
        for (row,owner) in self.rows.iter().zip(owners) {
            // Activation-only requests must bind their original batches even
            // without a token writer. Empty worker writes never define drain.
            if row.count!=0 || !self.kv_enabled {
                for (activation,owner) in row.activations.iter().zip(owner) {
                    activation.bind_forward_owned(stream,owner)?;
                }
            }
            if row.count!=0 && self.kv_enabled {
                for worker in &row.workers {worker.guard.bind_stream_owned(stream.unwrap_or(0))?;}
            }
        }
        // This precedes clear/COW, restore and numerical forward. A failure in
        // those consumers is still a started compute and must drain private IO.
        for row in &self.rows {if row.count!=0 || !self.kv_enabled {row.state.begin_compute_owned()?;}}
        self.phase=Phase::Bound;
        Ok(())
    }
    fn accept(&mut self,successful:Vec<bool>) -> PyResult<()> {
        self.check_host()?;
        self.accept_native(successful).map_err(crate::client::error)
    }
    fn accept_native(&mut self, successful:Vec<bool>) -> NativeResult<()> {
        self.check_process_owned()?;
        if self.phase!=Phase::Bound {return Err(native_operation("native forward batch is not bound"));}
        if successful.len()!=self.rows.len() {return Err(authority_changed_owned());}
        for (row,success) in self.rows.iter_mut().zip(successful) {row.failed|=!success;}
        if self.verify_proposal {
            if self.rows.iter().any(|row| row.state.resources.lock().forward.verify.is_some()) {
                return Err(native_operation("native verify proposal has not been consumed"));
            }
            for row in &self.rows {
                if row.failed {continue;}
                let mut resources=row.state.resources.lock();
                resources.forward.verify=Some(VerifyWrite{begin:row.begin,end:checked_end_owned(row.begin,row.count)?,selected:row.selected.clone()});
            }
            self.phase=Phase::Accepted;
            return Ok(());
        }
        for row in &mut self.rows {if !row.failed {
            let end=checked_end_owned(row.begin,row.count)?;
            row.state.record_compute_end_owned(end)?;
            if row.count>0 && row.state.plan.outputs.iter().any(|group|group.name=="state_checkpoint") {
                row.checkpoint_points=vec![end];
            }
        }}
        self.phase=Phase::Accepted;
        Ok(())
    }

    /// The numerical verifier supplies its actual CPU count/path projection.
    /// Resource clipping, cursor/proposal validation and final page spans are
    /// native, over this SAME borrow. Complete metadata preflight precedes any
    /// cursor mutation; a later concurrent cancellation seals the whole cohort.
    fn accept_verified(&mut self,bases:Vec<usize>,counts:Vec<usize>,paths:Vec<Vec<usize>>,width:usize)->PyResult<()> {
        self.check_host()?;
        if self.phase!=Phase::Accepted || !self.verify_proposal || width==0
            || bases.len()!=self.rows.len() || counts.len()!=self.rows.len() || paths.len()!=self.rows.len() {
            return Err(authority_changed());
        }
        let mut accepted=Vec::with_capacity(self.rows.len());
        for (index,row) in self.rows.iter().enumerate() {
            if row.failed {accepted.push((row.begin,Vec::new()));continue;}
            let proposal=row.state.resources.lock().forward.verify.clone()
                .ok_or_else(||PyRuntimeError::new_err("accepted verify has no original native proposal"))?;
            let count=counts[index];
            let end=checked_end(bases[index],count)?;
            let path_base=index.checked_mul(width).ok_or_else(authority_changed)?;
            let path_stop=path_base.checked_add(width).ok_or_else(authority_changed)?;
            if count==0 || count>width || bases[index]!=row.begin || bases[index]!=row.state.accepted_end()
                || proposal.begin!=row.begin || proposal.end!=checked_end(row.begin,row.count)? || end>proposal.end
                || paths[index].len()<count || paths[index][..count].iter().any(|step|*step<path_base || *step>=path_stop)
                || paths[index][..count].iter().copied().collect::<HashSet<_>>().len()!=count {
                return Err(PyValueError::new_err("accepted verify cursor/path does not match the owned proposal"));
            }
            if row.state.plan.outputs.iter().any(|group|group.name=="state_checkpoint")
                && metadata_count(&row.state.plan.metadata,"native_state_checkpoint_terminal_slots",1)?<count {
                return Err(PyValueError::new_err("verify capture lacks reserved terminal slots"));
            }
            let mut selected=Vec::new();
            for mut write in proposal.selected {
                if write.first_page.checked_mul(row.context.page_size).ok_or_else(authority_changed)?>=end {continue;}
                write.end=write.end.min(end);
                let stop=write.end/row.context.page_size+usize::from(write.end%row.context.page_size!=0);
                let count=stop.checked_sub(write.first_page).ok_or_else(authority_changed)?;
                if count>write.slots.len() {return Err(authority_changed());}
                write.slots.truncate(count);
                selected.push(write);
            }
            accepted.push((end,selected));
        }
        for (row,(end,_)) in self.rows.iter().zip(&accepted) {
            if row.failed {continue;}
            if let Err(error)=row.state.record_compute_end(*end) {
                for row in &self.rows {row.state.close_compute_admission();}
                self.phase=Phase::Failed;
                return Err(error);
            }
        }
        for (index,(row,(end,selected))) in self.rows.iter_mut().zip(accepted).enumerate() {
            row.state.resources.lock().forward.verify.take();
            if row.failed {row.selected.clear();row.accepted_path.clear();row.checkpoint_points.clear();continue;}
            row.count=end-row.begin;row.selected=selected;
            row.accepted_path=paths[index][..counts[index]].iter().map(|step|step-index*width).collect();
            if row.state.plan.outputs.iter().any(|group|group.name=="state_checkpoint") {
                row.checkpoint_points=(row.begin+1..=end).collect();
            }
        }
        self.verify_proposal=false;
        Ok(())
    }

    /// All checkpoint policy/capacity choices are native. The numerical
    /// boundary receives only exact source endpoints/path indices to project
    /// actual tensors; it never chooses a row, anchor, destination or grant.
    fn checkpoint_plan(&self)->PyResult<Vec<(usize,usize,bool)>> {
        self.check_host()?;
        if self.phase!=Phase::Accepted {return Err(PyRuntimeError::new_err("checkpoint capture requires accepted numerical output"));}
        if self.verify_proposal {return Ok(Vec::new());}
        let mut result=Vec::new();
        for (index,row) in self.rows.iter().enumerate() {
            if row.failed || row.checkpoint_points.is_empty() {continue;}
            let end=checked_end(row.begin,row.count)?;
            let stride=metadata_count(&row.state.plan.metadata,"native_state_checkpoint_stride",0)?;
            let limit=metadata_count(&row.state.plan.metadata,"native_state_checkpoint_limit",end)?;
            let anchors=if stride==0 {HashSet::new()}else {
                use omni_flow_data_flow_v2::global_param::checkpoint::retention::RetentionPolicy;
                let policy:RetentionPolicy=serde_json::from_value(json!({"kind":"interval_checkpoints","stride":stride,"save_terminal":true}))
                    .map_err(|error|PyValueError::new_err(error.to_string()))?;
                policy.capture_ends(u64::try_from(row.begin).map_err(|_|authority_changed())?,
                    u64::try_from(end).map_err(|_|authority_changed())?,false).map_err(crate::client::error)?
                    .into_iter().filter_map(|point|usize::try_from(point).ok()).filter(|point|*point<=limit).collect::<HashSet<_>>()
            };
            for point in &row.checkpoint_points {result.push((index,*point,anchors.contains(point)));}
        }
        Ok(result)
    }

    /// Fixed native resource operation around a startup-bound numerical layout.
    /// Schema stays Rust-to-Rust: no JSON/Python dict round trip and no model
    /// callback receives destination capabilities or a resource close plan.
    fn restore_layout(&mut self,py:Python<'_>,layout:&NativeNumericalLayout,slots:&[NumericalStateSlots])->PyResult<()> {
        if slots.len()!=self.rows.len() {return Err(authority_changed());}
        for (index,slot) in slots.iter().enumerate() {
            if self.rows[index].failed {continue;}
            let request=NativePreparedRequest{state:self.rows[index].state.clone()};
            let begin=self.rows[index].begin;
            if self.rows[index].state.plan.session_hold
                && self.rows[index].state.plan.outputs.iter().any(|group|group.name=="state_checkpoint") {
                layout.preflight_row(self,index,begin,slot)?;
                let retained=layout.clone_numerical(py);
                let previous=self.rows[index].state.resources.lock().forward.terminal_layout.replace((retained,slot.clone()));
                drop(previous);
            }
            if checkpoint::restore_required(self,&request,begin)? {
                let targets=layout.restore_targets(py,self,index,begin,slot)?;
                checkpoint::restore_typed(self,py,&request,begin,targets,layout.schema())?;
            }
        }
        Ok(())
    }
    fn capture_layout(&mut self,py:Python<'_>,layout:&NativeNumericalLayout,slots:&[NumericalStateSlots])->PyResult<()> {
        if slots.len()!=self.rows.len() {return Err(authority_changed());}
        let plan=self.checkpoint_plan()?;
        for (index,end,anchor) in plan {
            if !self.rows[index].accepted_path.is_empty() && end!=self.rows[index].state.accepted_end() {
                return Err(PyRuntimeError::new_err("accepted intermediate checkpoint requires actual verifier scratch tensor projection"));
            }
            let can_defer_to_device_ring = !anchor
                && !self.rows[index].context.host
                && self.rows[index].accepted_path.is_empty()
                && layout.can_d2d_pack()
                && !(end == self.rows[index].state.plan.prefill_len
                    && metadata_count(&self.rows[index].state.plan.metadata, "max_new_tokens", 1)? <= 1);
            if can_defer_to_device_ring {
                let retained = layout.clone_numerical(py);
                let previous = self.rows[index].state.resources.lock().forward.terminal_layout.replace((retained, slots[index].clone()));
                drop(previous);
                checkpoint::defer_device_snapshot(self, py, index, end, layout, &slots[index])?;
                continue;
            }
            let sources=layout.sources(py,self,index,end,&slots[index])?;
            let request=NativePreparedRequest{state:self.rows[index].state.clone()};
            checkpoint::capture(self,py,&request,end,sources,anchor,None,None)?;
        }
        Ok(())
    }

    /// Actual intermediate Tensor snapshots are numerical data. Native policy
    /// independently requires exact endpoint coverage and chooses all rows and
    /// anchors; callers cannot clip the accepted cursor or forge a completion.
    fn capture_verifier_sources(&mut self,py:Python<'_>,sources:Vec<(usize,usize,Vec<(String,Py<PyAny>)>)>)->PyResult<()> {
        let expected=self.checkpoint_plan()?;
        if sources.len()!=expected.len() || sources.iter().zip(&expected)
            .any(|((row,end,_),(expected_row,expected_end,_))|row!=expected_row || end!=expected_end) {
            return Err(PyValueError::new_err("verifier numerical snapshots do not cover every accepted native endpoint"));
        }
        for ((index,end,sources),(_,_,anchor)) in sources.into_iter().zip(expected) {
            let request=NativePreparedRequest{state:self.rows[index].state.clone()};
            checkpoint::capture(self,py,&request,end,sources,anchor,None,None)?;
        }
        Ok(())
    }

    fn plan_publications_native(&mut self) -> NativeResult<()> {
        for (index,row) in self.rows.iter().enumerate() {
            if row.failed {continue;}
            let page_size=row.context.page_size;
            let metadata=&row.state.plan.metadata;
            let lookahead=metadata_count_owned(metadata,"kv_content_lookahead",0)?;
            let include_final_tail=row.state.plan.publication_context.is_some()
                && !row.state.plan.session_hold
                && row.state.plan.publish_final_tail;
            let prefill_stop=if include_final_tail {
                row.state.plan.prefill_len.saturating_sub(lookahead).div_ceil(page_size)
            } else {
                row.state.plan.prefill_len.saturating_sub(lookahead)/page_size
            };
            for write in &row.selected {
                let worker=&row.workers[write.span];
                let end=write.end;
                let mut start=write.first_page;
                let row_final_tail=include_final_tail && end>=row.state.plan.prefill_len;
                let mut stop=if row.state.plan.session_hold {
                    end/page_size
                } else if row_final_tail {
                    end.div_ceil(page_size).min(prefill_stop)
                } else {
                    (end/page_size).min(prefill_stop)
                };
                if row.state.plan.session_hold {
                    let stride=metadata_count_owned(metadata,"native_publication_stride",1)?;
                    let base=metadata_count_owned(metadata,"native_publication_start",0)?/page_size;
                    if stride==0 || base>start {return Err(native_operation("held publication cadence differs from its private range"));}
                    start=worker.first.max(base+(start-base)/stride*stride);
                    stop=base+(stop.checked_sub(base).ok_or_else(authority_changed_owned)?)/stride*stride;
                    let span_stop=worker.first.checked_add(worker.slots.len()).ok_or_else(authority_changed_owned)?;
                    if end>=span_stop.checked_mul(page_size).ok_or_else(authority_changed_owned)? {stop=span_stop;}
                    let limit=metadata_count_owned(metadata,"native_publication_limit",usize::MAX)?;
                    if limit!=usize::MAX {
                        stop=stop.min(limit/page_size);
                    }
                }
                // A computed page is not publishable until its content identity
                // dependencies exist. The controller may publish the remaining
                // tail after accepting additional output identities.
                let dependency_end=row.state.plan.prefill_len.max(row.state.accepted_end());
                let dependency_stop=if row_final_tail {
                    dependency_end.saturating_sub(lookahead).div_ceil(page_size)
                } else {
                    dependency_end.saturating_sub(lookahead)/page_size
                };
                stop=stop.min(dependency_stop);
                while start<stop {
                    let boundary=worker.first.checked_add(((start-worker.first)/256+1).checked_mul(256).ok_or_else(authority_changed_owned)?).ok_or_else(authority_changed_owned)?;
                    let finish=boundary.min(stop);
                    if row.state.plan.session_hold && start<prefill_stop && prefill_stop<finish {
                        self.publication.push(PublicationRow{request:index,worker:write.span,first:start,stop:prefill_stop});
                        self.publication.push(PublicationRow{request:index,worker:write.span,first:prefill_stop,stop:finish});
                    }else{self.publication.push(PublicationRow{request:index,worker:write.span,first:start,stop:finish});}
                    start=finish;
                }
                if row.context.rank==0 && row.state.plan.session_hold {
                    self.output[index]["extra"]["native_held_end"]=json!(row.state.accepted_end());
                }else if row.context.rank==0 && row.state.plan.publication_context.is_none() {
                    let producer={worker.guard.inner.state.lock().producer.clone()};
                    if let Some(producer)=producer {
                        let pending_start=worker.first.max((end/page_size).min(prefill_stop));
                        let pending_stop=end/page_size+usize::from(end%page_size!=0);
                        let tail=end>pending_start.checked_mul(page_size).ok_or_else(authority_changed_owned)?;
                        self.output[index]["tail"]=json!(tail);
                        if tail {
                            let ticket=match producer {
                                super::Producer::Kv(value)=>serde_json::to_string(&value.inner.ticket()),
                            }.map_err(|error|native_invalid(error.to_string()))?;
                            // Preserve the existing tail-only projection: copy
                            // the selected suffix, never clone the full table.
                            let selected={
                                let resources=row.state.resources.lock();
                                let slots=resources.token_slots.as_deref().unwrap_or(&row.state.plan.slots);
                                slots.get(pending_start..pending_stop).ok_or_else(authority_changed_owned)?.to_vec()
                            };
                            self.output[index]["extra"]["native_sequence_producer"]=json!(ticket);
                            self.output[index]["extra"]["native_sequence_slots"]=json!(selected);
                            self.output[index]["extra"]["native_sequence_start"]=json!(pending_start*page_size);
                            self.output[index]["extra"]["native_sequence_end"]=json!(end);
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn submit_local(&mut self,stream:Option<u64>) -> PyResult<Vec<String>> {
        self.check_host()?;
        self.submit_local_native(stream).map_err(crate::client::error)
    }
    fn submit_local_native(&mut self, stream:Option<u64>) -> NativeResult<Vec<String>> {
        self.check_process_owned()?;
        if self.phase!=Phase::Accepted {return Err(native_operation("native forward output has not been accepted"));}
        // A caller cannot substitute an unrelated stream as completion proof.
        // Joined target/draft streams require the explicit native bundle join
        // contract before this can be broadened beyond the original stream.
        if self.rows.iter().any(|row|row.context.host!=stream.is_none() || row.context.stream!=stream.unwrap_or(0)) {
            return Err(authority_changed_owned());
        }
        if self.verify_proposal {self.phase=Phase::LocalComplete;return Ok(Vec::new());}
        // Once numerical kernels ran, local failures are projected for the
        // existing actual TP outcome collective instead of skipping it.
        if let Some(error)=self.rows.iter().find_map(|row| {
            let resources=row.state.resources.lock();
            (!resources.forward.pending_checkpoints.is_empty()).then(||
                native_operation("publication requires every admitted checkpoint field to complete"))
        }) {
            self.local_errors.push(error.to_string());
        }else if let Err(error)=self.plan_publications_native() {
            self.local_errors.push(error.to_string());
            self.publication.clear();
        }
        if omni_flow_llm_engine::generate::GenerateTrace::output_diagnostics_enabled() {
            omni_flow_llm_engine::generate::GenerateTrace::output_event("forward_publications",json!({"rows":self.rows.len(),"publications":self.publication.len(),"errors":self.local_errors,"failed":self.rows.iter().map(|r|r.failed).collect::<Vec<_>>()}));
        }
        for publication in &self.publication {
            let row=&self.rows[publication.request];
            let worker=&row.workers[publication.worker];
            let result=(|| {
                if row.state.plan.publication_context.is_some() {
                    let descriptor=worker.guard.completion_descriptor_owned(publication.first,publication.stop)?;
                    worker.guard.submit_request_publication_completion_owned(&row.state,worker.activation.as_ref(),&descriptor,stream)?;
                    {
                        let mut resources=row.state.resources.lock();
                        if let Some(target)=resources.workers.get_mut(publication.worker) {
                            target.published_stop=target.published_stop.max(publication.stop);
                        }
                    }
                    if row.context.rank==0 {
                        let first_offset=publication.first.checked_sub(worker.first).ok_or_else(authority_changed_owned)?;
                        let stop_offset=publication.stop.checked_sub(worker.first).ok_or_else(authority_changed_owned)?;
                        if let Some(slots)=worker.slots.get(first_offset..stop_offset) {
                            let extra=self.output[publication.request]["extra"].as_object_mut().expect("native output metadata");
                            let published=extra.entry("native_context_published_slots").or_insert_with(||json!([])).as_array_mut().expect("native published slots");
                            for &slot in slots {published.push(json!(slot));}
                        }
                    }
                    return Ok::<_,DataFlowError>(());
                }
                let (ticket,descriptor,slots)=worker.guard.completion_plan_owned(publication.first,publication.stop)?;
                worker.guard.submit_request_publication_completion_owned(&row.state,worker.activation.as_ref(),&descriptor,stream)?;
                if worker.guard.publication_delegate_owned()? {
                    let proof=json!({"ticket":ticket,"slots":slots,"start":publication.first*row.context.page_size,"end":publication.stop*row.context.page_size});
                    let extra=self.output[publication.request]["extra"].as_object_mut().expect("native output metadata");
                    extra.entry("native_complete_proofs").or_insert_with(||json!([])).as_array_mut().expect("native proofs").push(proof);
                }
                Ok::<_,DataFlowError>(())
            })();
            if let Err(error)=result {self.local_errors.push(error.to_string());}
        }
        self.phase=Phase::LocalComplete;
        Ok(self.local_errors.clone())
    }
}

#[pymethods]
impl NativeForwardBatch {
    #[new]
    fn new(py:Python<'_>,requests:Vec<Py<NativePreparedRequest>>,ranges:Vec<(usize,usize)>,
        slots:Vec<Vec<u32>>,rank:u32,device:String,page_size:usize,verify_proposal:bool,kv_enabled:bool)->PyResult<Self> {
        let handles=requests.into_iter().map(|request|request.borrow(py).state.clone()).collect::<Vec<_>>();
        let progress=handles.first().ok_or_else(||PyValueError::new_err("native batch requires actual request resources"))?.progress()?;
        let _host=progress.checked_compute_host()?;
        py.without_gil(||prepare(handles,ranges,slots,rank,device,page_size,verify_proposal,kv_enabled,progress))
    }
    #[pyo3(signature=(stream,owner=None))]
    fn begin(&mut self,py:Python<'_>,stream:Option<u64>,owner:Option<Py<PyAny>>)->PyResult<()> {
        let owners=self.rows.iter().map(|row|row.activations.iter().map(|_|owner.as_ref().map(|owner|owner.clone_ref(py))).collect()).collect::<Vec<_>>();
        let result=py.without_gil(||self.bind(stream,owners));
        if result.is_err(){
            self.phase=Phase::Failed;
            for row in &self.rows {row.state.close_compute_admission();}
        }
        result
    }
    fn accept_outputs(&mut self,py:Python<'_>,successful:Vec<bool>)->PyResult<()> {py.without_gil(||self.accept(successful))}
    /// Only numerical checkpoint source selection remains in the adapter. The
    /// positions are accepted native cursors, not another Python ledger.
    fn checkpoint_ranges(&self)->PyResult<Vec<(usize,usize,usize)>> {
        if self.phase!=Phase::Accepted {return Err(PyRuntimeError::new_err("native outputs have not been accepted"));}
        Ok(self.rows.iter().enumerate().filter(|(_,row)|!row.failed && !self.verify_proposal && row.state.plan.outputs.iter().any(|group|group.name=="state_checkpoint"))
            .map(|(index,row)|(index,row.begin,row.state.accepted_end())).collect())
    }
    fn submit_publications(&mut self,py:Python<'_>,stream:Option<u64>)->PyResult<Vec<String>> {
        py.without_gil(||self.submit_local(stream))
    }
    fn needs_publication_agreement(&self)->PyResult<bool> {
        if self.phase!=Phase::LocalComplete {return Err(PyRuntimeError::new_err("native local publication is incomplete"));}
        Ok(!self.publication.is_empty() || !self.local_errors.is_empty())
    }
    fn restore_checkpoint_required(&self,request:PyRef<'_,NativePreparedRequest>,begin:usize)->PyResult<bool> {
        checkpoint::restore_required(self,&request,begin)
    }
    fn restore_checkpoint_targets(&mut self,py:Python<'_>,request:PyRef<'_,NativePreparedRequest>,begin:usize,
        targets:Vec<(String,Vec<(usize,Py<PyAny>)>)>,schema:&Bound<'_,PyAny>)->PyResult<()> {
        checkpoint::restore(self,py,&request,begin,targets,schema)
    }
    #[pyo3(signature=(request,end,sources,anchor=false,row=None,group=None))]
    fn capture_checkpoint_sources(&mut self,py:Python<'_>,request:PyRef<'_,NativePreparedRequest>,end:usize,
        sources:Vec<(String,Py<PyAny>)>,anchor:bool,row:Option<usize>,group:Option<&str>)->PyResult<usize> {
        checkpoint::capture(self,py,&request,end,sources,anchor,row,group)
    }
    /// Numerical slot geometry only; no guard/grant/publication handle is
    /// exported to Python. Original preparation validated all component IDs.
    fn state_slots(&self,py:Python<'_>,request:PyRef<'_,NativePreparedRequest>,group:&str)->PyResult<(Vec<usize>,Vec<usize>)> {
        let state=self.numerical_state(&request)?;
        py.without_gil(||state_slot_geometry(&state,group))
    }
    fn resident_slot(&self,py:Python<'_>,request:PyRef<'_,NativePreparedRequest>,group:&str,slot:usize)->PyResult<usize> {
        let state=self.numerical_state(&request)?;
        py.without_gil(|| {
            let (resident,_)=state_slot_geometry(&state,group)?;
            if resident!=[slot] {return Err(PyValueError::new_err("linear checkpoint slot differs from native allocation"));}
            Ok(slot)
        })
    }
    fn window_segments(&self,py:Python<'_>,request:PyRef<'_,NativePreparedRequest>,group:&str,
        end:usize,window:usize,page_size:usize,tensor_rows:usize)->PyResult<Vec<(usize,usize,usize)>> {
        let state=self.numerical_state(&request)?;
        py.without_gil(||window_geometry(&state,group,end,window,page_size,tensor_rows))
    }
    fn preserves_resource_group(&self,py:Python<'_>,request:PyRef<'_,NativePreparedRequest>,group:&str)->PyResult<bool> {
        let state=self.numerical_state(&request)?;
        py.without_gil(||preserves_group(&state,group))
    }
    /// `agreed` is only the necessary existing actual ProcessGroup transport
    /// projection. The resource/result algorithm and proof metadata stay here.
    fn publication_agreed(&mut self,py:Python<'_>,agreed:Vec<Vec<String>>)->PyResult<Py<PyAny>> {
        let output=self.finish_publication_owned(agreed)?;
        crate::value::project(py,&Value::Array(output)).map(|value|value.unbind())
    }
    /// Failure returns borrows to the original sealed/terminal owner; it does
    /// not synchronously wait, close, ACK or fabricate a successful fence.
    fn failed(&mut self,py:Python<'_>)->PyResult<()> {
        self.check_host()?;
        self.phase=Phase::Failed;
        for row in &self.rows {row.state.close_compute_admission();}
        let rows=std::mem::take(&mut self.rows);
        py.without_gil(||drop(rows));
        Ok(())
    }
}

fn resources_field_conflicts(state: &PreparedRequestState, name: &str) -> bool {
    state
        .resources
        .lock()
        .forward
        .sample_metadata
        .get(name)
        .is_some_and(|value| !value.is_array())
}

impl NativeForwardBatch {
    /// Native scheduler consumption retains metadata directly in the original
    /// request, without projecting a Python dict to recover the same fields.
    /// This finishes the local batch only; final publication receipts remain
    /// owned by generate's original terminal and still gate retirement.
    fn finish_publication_owned(&mut self,agreed:Vec<Vec<String>>) -> PyResult<Vec<Value>> {
        self.check_host()?;
        self.finish_publication_owned_native(agreed).map_err(crate::client::error)
    }
    fn finish_publication_owned_native(&mut self,agreed:Vec<Vec<String>>)->NativeResult<Vec<Value>> {
        self.check_process_owned()?;
        if self.phase!=Phase::LocalComplete {return Err(native_operation("native publication agreement is out of order"));}
        if agreed.is_empty() || agreed.iter().any(|errors|!errors.is_empty()) || !self.local_errors.is_empty() {
            self.phase=Phase::Failed;
            for row in &self.rows {row.state.close_compute_admission();}
            return Err(native_operation(format!("native publication snapshot failed: {agreed:?}; local={:?}",self.local_errors)));
        }
        if omni_flow_llm_engine::generate::GenerateTrace::output_diagnostics_enabled() {
            omni_flow_llm_engine::generate::GenerateTrace::output_event("forward_metadata_retention",json!({"proof_counts":self.output.iter().map(|r|r["extra"].get("native_complete_proofs").and_then(Value::as_array).map(Vec::len)).collect::<Vec<_>>()}));
        }
        self.retain_output_metadata_native()?;
        self.phase=Phase::Done;
        self.rows.clear();
        Ok(std::mem::take(&mut self.output))
    }

    /// Called only after the same batch's actual resource outcome agreement.
    /// This cannot settle a publication receipt or authorize a resource ACK.
    fn retain_output_metadata(&mut self) -> PyResult<()> {
        self.check_host()?;
        self.retain_output_metadata_native().map_err(crate::client::error)
    }
    fn retain_output_metadata_native(&mut self) -> NativeResult<()> {
        if self.rows.len() != self.output.len() {
            return Err(authority_changed_owned());
        }
        let mut staged = Vec::with_capacity(self.rows.len());
        for (row, output) in self.rows.iter_mut().zip(&self.output) {
            let mut metadata = output
                .get("extra")
                .and_then(Value::as_object)
                .ok_or_else(authority_changed_owned)?
                .clone();
            let sample = row
                ._borrowed
                .as_mut()
                .ok_or_else(authority_changed_owned)?
                .projection()
                .sample_notification_owned()
                ?;
            if let Some(sample) = sample {
                metadata
                    .entry("native_output_rows")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .ok_or_else(authority_changed_owned)?
                    .push(sample);
            }
            if ["native_complete_proofs", "native_output_rows", "native_context_published_slots"]
                .iter()
                .any(|key| metadata.get(*key).is_some_and(|value| !value.is_array()))
            {
                return Err(authority_changed_owned());
            }
            let tail = output
                .get("tail")
                .and_then(Value::as_bool)
                .ok_or_else(authority_changed_owned)?;
            // Existing incremental ledger types are checked before any row
            // advances its sample frontier. Concurrent consumers may remove
            // arrays, but never replace them with another representation.
            let resources = row.state.resources.lock();
            if ["native_complete_proofs", "native_output_rows", "native_context_published_slots"]
                .iter()
                .any(|key| {
                    resources
                        .forward
                        .output_metadata
                        .get(*key)
                        .is_some_and(|value| !value.is_array())
                })
            {
                return Err(authority_changed_owned());
            }
            drop(resources);
            let mut groups = Vec::new();
            for (index, group) in row.state.plan.outputs.iter().enumerate() {
                if group.name == "primary" || group.name == "state_checkpoint" {
                    continue;
                }
                let packets = row
                    ._borrowed
                    .as_mut()
                    .ok_or_else(authority_changed_owned)?
                    .projection()
                    .group_notifications_owned(index)
                    ?;
                if packets
                    .keys()
                    .any(|name| resources_field_conflicts(&row.state, name))
                {
                    return Err(native_invalid(
                        "independent output packet conflicts with numerical metadata",
                    ));
                }
                groups.push((index, packets));
            }
            staged.push((metadata, tail, groups));
        }
        for ((row, output), (metadata, tail, groups)) in
            self.rows.iter_mut().zip(&mut self.output).zip(staged)
        {
            let mut resources = row.state.resources.lock();
            let ledger = &mut resources.forward;
            ledger.private_tail = tail;
            if !tail {
                ledger.output_metadata.remove("native_sequence_producer");
            }
            for (key, value) in &metadata {
                if matches!(
                    key.as_str(),
                    "native_complete_proofs" | "native_output_rows" | "native_context_published_slots"
                ) {
                    let incoming = value.as_array().expect("preflighted incremental metadata");
                    ledger
                        .output_metadata
                        .entry(key.clone())
                        .or_insert_with(|| json!([]))
                        .as_array_mut()
                        .expect("native incremental ledger type")
                        .extend(incoming.iter().cloned());
                } else {
                    ledger.output_metadata.insert(key.clone(), value.clone());
                }
            }
            for (_, packets) in &groups {
                for (name, packets) in packets {
                    let incoming = packets.as_array().expect("native auxiliary packet array");
                    ledger
                        .sample_metadata
                        .entry(name.clone())
                        .or_insert_with(|| json!([]))
                        .as_array_mut()
                        .expect("preflighted native auxiliary packet array")
                        .extend(incoming.iter().cloned());
                }
            }
            drop(resources);
            let projection = row
                ._borrowed
                .as_mut()
                .expect("preflighted original projection")
                .projection();
            projection.commit_sample_notification_owned();
            for (index, _) in groups {
                projection
                    .commit_group_notifications_owned(index)
                    ?;
            }
            output["extra"] = Value::Object(metadata);
        }
        Ok(())
    }

}

/// Incremental business DTO over the original request ledger. These proofs
/// describe accepted publication submissions, never their physical outcome.
/// Only incremental arrays are consumed; the current tail/frontier remains
/// available for subsequent result projections of the same request.
#[derive(Clone,Debug,PartialEq,Eq)]
pub(crate) enum NumericalOutputDestination { HiddenStates, CustomizedInfo, RoutedExperts{start:usize} }
#[derive(Clone)]
pub(crate) struct SchedulerOutput {
    pub(crate) resource_metadata: Value,
    pub(crate) sample_metadata: Map<String,Value>,
    pub(crate) output_destinations: std::collections::BTreeMap<String,NumericalOutputDestination>,
    pub(crate) customized_metadata: Map<String,Value>,
}

fn scheduler_output_snapshot(ledger:&ForwardLedger)->NativeResult<SchedulerOutput> {
    ledger.ensure_completion_confirmed_owned()?;
    if ["native_complete_proofs","native_output_rows","native_context_published_slots"].iter().any(|key|
        ledger.output_metadata.get(*key).is_some_and(|value|!value.is_array())) {
        return Err(DataFlowError::Metadata("native scheduler incremental metadata must be arrays".into()));
    }
    Ok(SchedulerOutput {resource_metadata:Value::Object(ledger.output_metadata.clone()),sample_metadata:ledger.sample_metadata.clone(),output_destinations:ledger.output_destinations.clone(),customized_metadata:ledger.customized_metadata.clone()})
}

/// Conversion is fallible and must run outside native locks. The scheduler
/// previews the entire ordered batch before consuming a single incremental
/// proof, then commits this exact observation on its original ledger.
pub(crate) fn preview_scheduler_output_owned(state:&PreparedRequestState)->NativeResult<SchedulerOutput> {
    scheduler_output_snapshot(&state.resources.lock().forward)
}
pub(crate) fn consume_scheduler_output_owned(state:&PreparedRequestState,preview:&SchedulerOutput)->NativeResult<()> {
    let mut resources=state.resources.lock();let ledger=&mut resources.forward;
    ledger.ensure_completion_confirmed_owned()?;
    if ledger.sample_metadata!=preview.sample_metadata || ledger.output_destinations!=preview.output_destinations || ledger.customized_metadata!=preview.customized_metadata || ["native_complete_proofs","native_output_rows","native_context_published_slots"].iter()
        .any(|key|ledger.output_metadata.get(*key)!=preview.resource_metadata.get(*key)) {
        return Err(DataFlowError::Stale("native scheduler output changed before exact consumption".into()));
    }
    for key in ["native_complete_proofs","native_output_rows","native_context_published_slots"] {ledger.output_metadata.remove(key);}
    Ok(())
}

/// One original-ledger capture for the scheduler's two distinct wire domains.
/// Business snapshots never merge into resource proof/ready metadata. Check
/// every incremental representation before consuming either proof array.
pub(crate) fn take_scheduler_output_owned(state:&PreparedRequestState)->NativeResult<SchedulerOutput> {
    let mut resources=state.resources.lock();
    let ledger=&mut resources.forward;
    let result=scheduler_output_snapshot(ledger)?;
    for key in ["native_complete_proofs","native_output_rows","native_context_published_slots"] {
        ledger.output_metadata.remove(key);
    }
    Ok(result)
}
pub(crate) fn take_output_metadata_owned(state:&PreparedRequestState)->NativeResult<Value> {
    take_scheduler_output_owned(state).map(|output|output.resource_metadata)
}
pub(crate) fn take_output_metadata(state:&PreparedRequestState)->PyResult<Value> {
    take_output_metadata_owned(state).map_err(crate::client::error)
}
pub(crate) fn has_private_tail(state:&PreparedRequestState)->bool {
    state.resources.lock().forward.private_tail
}

/// Convert the actual final numerical token count into the absolute model
/// state endpoint. Zero generated tokens retains the completed prompt state;
/// one token is sampled from that same state. Additional tokens each require
/// one more computed position. Append requests already carry absolute prefill.
pub(crate) fn terminal_numerical_end(prefill:usize,accepted:usize,generated:usize)->NativeResult<usize> {
    let end=if generated==0 {prefill}else {
        prefill.checked_add(generated-1).ok_or_else(||DataFlowError::Invalid("terminal numerical endpoint overflow".into()))?
    };
    if end==0 || end>accepted {return Err(DataFlowError::Invalid("terminal numerical endpoint exceeds accepted computation".into()));}
    Ok(end)
}

pub(crate) fn request_terminal_checkpoint_owned(state:&PreparedRequestState,end:usize)->NativeResult<()> {
    if end<state.plan.prefix_len || end==0 || end>state.accepted_end() {
        return Err(DataFlowError::Invalid("terminal checkpoint endpoint differs from original accepted range".into()));
    }
    let mut resources=state.resources.lock();
    if resources.forward.requested_terminal_end.is_some_and(|prior|prior!=end) {
        return Err(DataFlowError::Invalid("terminal checkpoint numerical endpoint changed after selection".into()));
    }
    resources.forward.requested_terminal_end=Some(end);
    Ok(())
}

/// Logical successful terminal cursor; physical compute/fences keep their
/// independently recorded accepted endpoint. Failed/cancelled work never rolls
/// a retained writer forward using a visible-output projection.
pub(crate) fn terminal_accepted_end_owned(state:&PreparedRequestState,cancelled:bool)->NativeResult<usize> {
    if cancelled || !state.compute_started() || state.generation_unsuccessful_owned()? {return Ok(state.accepted_end());}
    state.resources.lock().forward.requested_terminal_end.ok_or_else(||
        DataFlowError::Metadata("successful computed request has no numerical terminal endpoint".into()))
}

/// Called only by the original terminal after every physical publication,
/// copy, worker and activation fence joined, before any resource retirement.
/// A late failure/cancel is checked again by original Entry.complete_terminal.
pub(crate) fn complete_terminal_checkpoint_owned(state:&PreparedRequestState,cancelled:bool)->NativeResult<()> {
    if cancelled || !state.compute_started() || !state.plan.outputs.iter().any(|group|group.name=="state_checkpoint") {
        return Ok(());
    }
    if state.generation_unsuccessful_owned()? {return Ok(());}
    let end=state.resources.lock().forward.requested_terminal_end
        .ok_or_else(||DataFlowError::Metadata("successful computed checkpoint request has no exact numerical terminal endpoint".into()))?;
    select_terminal_checkpoint_owned(state,end)
}

/// Select only a physically completed, still-current numerical snapshot. This
/// local mutation belongs to the same original request, not a Python Req flag.
pub(crate) fn select_terminal_checkpoint(state:&PreparedRequestState,end:usize)->PyResult<()> {
    select_terminal_checkpoint_owned(state,end).map_err(crate::client::error)
}
pub(crate) fn select_terminal_checkpoint_owned(state:&PreparedRequestState,end:usize)->NativeResult<()> {
    let mut resources=state.resources.lock();
    resources.forward.ensure_completion_confirmed_owned()?;
    if end==0 || end>state.accepted_end() {
        return Err(DataFlowError::Invalid("terminal checkpoint exceeds accepted computation".into()));
    }
    if !resources.forward.pending_checkpoints.is_empty() {
        return Err(DataFlowError::Metadata("terminal checkpoint has incomplete state fields".into()));
    }
    let row=resources.forward.checkpoint_recent.iter().find(|(point,_)|*point==end)
        .map(|(_,row)|*row).ok_or_else(||DataFlowError::Metadata("accepted terminal state has no completed native snapshot".into()))?;
    resources.forward.terminal_checkpoint=Some((end,row));
    Ok(())
}

/// Business metadata only. The original Control calls this after its physical
/// drain succeeds; projection itself neither closes resources nor permits ACK.
pub(crate) fn terminal_output(state:&PreparedRequestState,cancelled:bool,publication_errors:&[String])->PyResult<Value> {
    terminal_output_owned(state,cancelled,publication_errors).map_err(crate::client::error)
}
pub(crate) fn terminal_output_owned(state:&PreparedRequestState,cancelled:bool,publication_errors:&[String])->NativeResult<Value> {
    // Match the original publish_finished_req response contract even when no
    // state checkpoint was requested. Only prepared original worker producers
    // qualify; plan declarations alone cannot select a private retirement.
    let unsuccessful=!cancelled && publication_errors.is_empty() && state.compute_started() && state.generation_unsuccessful_owned()?;
    let (rank,workers,retired_context_candidates)={
        let mut resources=state.resources.lock();
        resources.forward.ensure_completion_confirmed_owned()?;
        if cancelled || !publication_errors.is_empty() || unsuccessful {return Ok(json!({}));}
        let end=resources.forward.requested_terminal_end;
        let page_size=resources.context.map(|context|context.page_size).unwrap_or(0);
        if let Some(end)=end {resources.forward.clip_terminal_output(end,state.plan.session_hold,page_size)?;}
        let rank=resources.context.map(|context|context.rank);
        let private=!state.plan.session_hold && state.plan.publication_context.is_none() && !resources.forward.private_tail && !resources.workers.is_empty();
        if private && rank.is_none() {return Err(DataFlowError::Stale("original compute context missing".into()));}
        let retired_context=!state.plan.session_hold && state.plan.publication_context.is_some() && !resources.workers.is_empty();
        (
            rank,
            if private && rank==Some(0) {resources.workers.clone()}else{Vec::new()},
            if retired_context && rank==Some(0) {resources.workers.clone()}else{Vec::new()},
        )
    };
    // Do not nest request-resources and original worker-state locks. These
    // short snapshots export values only, after the terminal physical fence.
    let tickets=workers.iter().filter(|worker|worker.publishable)
        .filter_map(|worker|worker.guard.inner.state.lock().producer.clone())
        .map(|producer|Ok(match producer {
            super::Producer::Kv(value)=>serde_json::to_string(&value.inner.ticket())?,
        })).collect::<NativeResult<Vec<_>>>()?;
    let retired_context_tickets=retired_context_candidates.iter()
        .filter_map(|worker| {
            let guard_state=worker.guard.inner.state.lock();
            if !guard_state.closed {return None;}
            Some(worker.guard.inner.ticket.clone())
        })
        .collect::<Vec<_>>();
    let mut resources=state.resources.lock();
    resources.forward.retain_terminal_private_producers(state.plan.session_hold || state.plan.publication_context.is_some(),rank,tickets.into_iter().map(Ok))?;
    resources.forward.retain_terminal_retired_context_writers(
        !state.plan.session_hold && state.plan.publication_context.is_some(),
        rank,
        retired_context_tickets.into_iter().map(Ok),
    )?;
    let Some((end,row))=resources.forward.terminal_checkpoint else {return Ok(json!({}));};
    if !resources.forward.pending_checkpoints.is_empty() || resources.forward.checkpoint_forward_end<end {
        return Err(DataFlowError::Metadata("checkpoint capture chain is shorter than terminal state".into()));
    }
    let rank=resources.context.ok_or_else(||DataFlowError::Stale("original compute context missing".into()))?.rank;
    let mut receipt=json!({"end":end,"rank":rank,"row":row});
    let stride=metadata_count_owned(&state.plan.metadata,"native_state_checkpoint_stride",0)?;
    if stride!=0 && state.plan.metadata.get("native_checkpoint_staging").is_none_or(Value::is_null) {
        let mut snapshots=resources.forward.completed_anchors.iter().filter(|(point,_)|**point<=end)
            .map(|(point,row)|json!({"end":point,"row":row})).collect::<Vec<_>>();
        snapshots.retain(|snapshot|snapshot["end"].as_u64()!=u64::try_from(end).ok());
        snapshots.push(json!({"end":end,"row":row}));
        receipt["snapshots"]=Value::Array(snapshots);
    }
    Ok(json!({"native_state_checkpoint":receipt}))
}

pub(crate) fn preserves_group(state:&PreparedRequestState,group:&str)->PyResult<bool> {
    let workers={state.resources.lock().workers.clone()};
            let matching=workers.iter().filter(|worker|state.plan.writers[worker.plan_index].resource_group.as_ref().is_some_and(|value|value.group_id==group)).collect::<Vec<_>>();
            if matching.is_empty() {return Ok(false);}
            if matching.len()!=1 {return Err(PyValueError::new_err("state preservation requires one original resource-group writer"));}
            let Some(activation)=&matching[0].activation else {return Ok(false);};
            let original=activation.owner.state.lock();
            if activation.activation.completed.load(std::sync::atomic::Ordering::Acquire)
                || !original.activation.as_ref().is_some_and(|current|Arc::ptr_eq(current,&activation.activation))
                || !original.ready || original.closed || original.recorded || original.recording
                || original.checkpoint_pending || original.checkpoint_failed {
                return Err(PyRuntimeError::new_err("state preservation requires the current active writer"));
            }
            if original.state_group.as_deref()!=Some(group) {return Err(PyValueError::new_err("state preservation group differs from native writer"));}
            Ok(original.cursor.is_some() && original.cursor==original.activation_start)

}

fn group_workers(state:&PreparedRequestState,group:&str,terminal:bool)->PyResult<Vec<RequestWorker>> {
    if (!terminal && state.compute_admission_closed()) || !state.preparation_succeeded() {
        return Err(crate::client::NativeBusy::new_err("request compute admission is closed or not prepared"));
    }
    let workers=state.resources.lock().workers.iter().filter(|worker|
        state.plan.writers[worker.plan_index].resource_group.as_ref().is_some_and(|value|value.group_id==group))
        .cloned().collect::<Vec<_>>();
    if workers.is_empty() {return Err(PyValueError::new_err("checkpoint lacks native resource-group placements"));}
    Ok(workers)
}
/// Numeric geometry from the original prepared receipts. Keep complete
/// component identity agreement; no legacy Python placement DTO is involved.
fn resource_slot_geometry(state:&PreparedRequestState,group:&str,kind:&str,terminal:bool)->PyResult<(Vec<usize>,Vec<String>)> {
    let workers=group_workers(state,group,terminal)?;
    if kind=="state_slots" && workers.len()!=1 {
        return Err(PyValueError::new_err("linear checkpoint requires one authorized resident group"));
    }
    let mut signature=None;
    for worker in &workers {
        let receipt=worker.placements.as_ref().ok_or_else(authority_changed)?;
        for row in receipt.components.iter().filter(|row|row.resource_group.as_ref().is_some_and(|value|value.group_id==group)) {
            if row.resource_group.as_ref().is_none_or(|value|value.kind!=kind) {
                return Err(PyValueError::new_err("native resource group has inconsistent placement kind"));
            }
            let roles=row.slot_roles.as_ref().filter(|roles|roles.len()==row.slots.len()).ok_or_else(authority_changed)?;
            let actual=(&row.slots,&row.canonical_positions,&row.position_space,roles);
            if let Some(prior) = signature.as_ref() {
                if prior != &actual {
                    return Err(PyValueError::new_err("native resource components have inconsistent slots, positions or roles"));
                }
            } else {
                let has_duplicate = if row.slots.len() <= 32 {
                    row.slots.iter().enumerate().any(|(i, s)| row.slots[i + 1..].contains(s))
                } else {
                    row.slots.iter().collect::<HashSet<_>>().len() != row.slots.len()
                };
                if row.slots.is_empty() || row.slots.iter().any(|slot| *slot == 0)
                    || has_duplicate
                    || roles.iter().any(|role| !matches!(role.as_str(), "resident" | "workspace")) {
                    return Err(PyValueError::new_err("native resource group requires distinct nonpadding slots with valid roles"));
                }
                signature = Some(actual);
            }
        }
    }
    let (slots,_,_,roles)=signature.ok_or_else(authority_changed)?;
    Ok((slots.clone(),roles.iter().map(|role|role.as_str().to_owned()).collect()))
}
pub(crate) fn state_slot_geometry(state:&PreparedRequestState,group:&str)->PyResult<(Vec<usize>,Vec<usize>)> {
    state_slot_geometry_for(state,group,false)
}
fn state_slot_geometry_for(state:&PreparedRequestState,group:&str,terminal:bool)->PyResult<(Vec<usize>,Vec<usize>)> {
    let (slots,roles)=resource_slot_geometry(state,group,"state_slots",terminal)?;
    let resident=slots.iter().zip(&roles).filter_map(|(slot,role)|(role=="resident").then_some(*slot)).collect::<Vec<_>>();
    let workspace=slots.iter().zip(&roles).filter_map(|(slot,role)|(role=="workspace").then_some(*slot)).collect::<Vec<_>>();
    if resident.len()!=1 {return Err(authority_changed());}
    Ok((resident,workspace))
}
pub(crate) fn window_slots(state:&PreparedRequestState,group:&str)->PyResult<(Vec<usize>,Vec<String>)> {
    resource_slot_geometry(state,group,"window_pages",false)
}
fn window_geometry(state:&PreparedRequestState,group:&str,end:usize,window:usize,page_size:usize,tensor_rows:usize)->PyResult<Vec<(usize,usize,usize)>> {
    window_geometry_for(state,group,end,window,page_size,tensor_rows,false)
}
fn window_geometry_for(state:&PreparedRequestState,group:&str,end:usize,window:usize,page_size:usize,tensor_rows:usize,terminal:bool)->PyResult<Vec<(usize,usize,usize)>> {
    if window==0 || page_size==0 {return Err(authority_changed());}
    let (slots,_roles)=resource_slot_geometry(state,group,"window_pages",terminal)?;
    let begin=end.saturating_sub(window);
    let stop_page=end/page_size+usize::from(end%page_size!=0);
    if stop_page-begin/page_size>slots.len() {return Err(PyValueError::new_err("window checkpoint exceeds the owned ring"));}
    let mut position=begin;
    let mut result=Vec::new();
    while position<end {
        let stop=(position/page_size+1).checked_mul(page_size).ok_or_else(authority_changed)?.min(end);
        let slot=slots[position/page_size%slots.len()];
        let physical=slot.checked_mul(page_size).and_then(|value|value.checked_add(position%page_size)).ok_or_else(authority_changed)?;
        let count=stop-position;
        if slot==0 || physical.checked_add(count).is_none_or(|stop|stop>tensor_rows) {return Err(PyValueError::new_err("window checkpoint references a slot outside its plane"));}
        let offset=position.checked_add(window).and_then(|value|value.checked_sub(end)).ok_or_else(authority_changed)?;
        result.push((offset,physical,count));
        position=stop;
    }
    Ok(result)
}

pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<token_outputs::NativeTokenOutputLayout>()?;
    module.add_class::<NativeForwardBatch>()?;
    module.add_class::<driver::NativeNumericalInvocation>()?;
    module.add_class::<driver::NativeNumericalDriver>()?;
    module.add_class::<bundle::NativeNumericalBundleDriver>()?;
    module.add_class::<sample::NativeNumericalSampler>()?;
    module.add_class::<verify::NativeVerifierLayout>()?;
    module.add_class::<NativeNumericalLayout>()
}

#[cfg(test)]
mod terminal_numerical_endpoint_tests {
    use super::terminal_numerical_end;
    #[test]
    fn prompt_zero_output_and_first_sample_share_the_computed_prompt_endpoint() {
        assert_eq!(terminal_numerical_end(64,64,0).unwrap(),64);
        assert_eq!(terminal_numerical_end(64,64,1).unwrap(),64);
        assert_eq!(terminal_numerical_end(64,65,2).unwrap(),65);
        // EOS clips the visible sample count, not the completed recent map.
        assert_eq!(terminal_numerical_end(64,65,1).unwrap(),64);
    }
    #[test]
    fn append_prefill_is_absolute_and_bad_ranges_do_not_saturate() {
        assert_eq!(terminal_numerical_end(128,130,3).unwrap(),130);
        assert!(terminal_numerical_end(0,0,0).is_err());
        assert!(terminal_numerical_end(65,64,0).is_err());
        assert!(terminal_numerical_end(65,65,2).is_err());
        assert!(terminal_numerical_end(usize::MAX,usize::MAX,2).is_err());
    }
}
