//! Per-request projections mounted on the existing resource owners.
//!
//! An Arc shared by several real workspace/worker owners does not grant another
//! lease. Claims remain exclusions in Registry, and WorkerOwner keeps its real
//! IO ledger. No resource-free request needs a synthetic workspace or owner.
use super::{request_binding::PreparedRequestProjection, NativeBusy, Registry};
use crate::request_plan::RequestPlan;
use omni_flow_data_flow_v2::types::{DataFlowError, Result as NativeResult};
use omni_native_runtime::bindings::async_loop::NativeProgress;
use omni_native_runtime::io::StateMutex;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, OnceLock, Weak,
};

pub(crate) struct PreparedRequestState {
    pub(crate) plan: Arc<RequestPlan>,
    registry: Weak<Registry>,
    // A projection of the original control loop's notification contract. This
    // neither owns resources nor supplies a second completion authority.
    progress: OnceLock<NativeProgress>,
    // Locator into the original admission Entry; never a second failure owner.
    generation: OnceLock<(Weak<crate::compute_control::Owner>, u64)>,
    // A completed numeric/business DTO only. It grants no lease and is set
    // only after the original physical terminal has succeeded.
    terminal_metadata: OnceLock<serde_json::Value>,
    projection: StateMutex<ProjectionSlot>,
    terminal_started: AtomicBool,
    retired: AtomicBool,
    accepted_end: AtomicUsize,
    compute_started: AtomicBool,
    prepared_success: AtomicBool,
    pub(crate) resources: StateMutex<super::request_workers::RequestResources>,
}

struct ProjectionSlot {
    value: Option<PreparedRequestProjection>,
    borrowed: bool,
    installed: bool,
    terminal_taken: bool,
}

impl PreparedRequestState {
    /// The plan can be mounted immediately after original resource reservation,
    /// before any accepted preparation IO finishes or a compute claim exists.
    pub(crate) fn new(registry: &Arc<Registry>, plan: Arc<RequestPlan>) -> Arc<Self> {
        Arc::new(Self {
            accepted_end: AtomicUsize::new(plan.prefix_len),
            compute_started: AtomicBool::new(false),
            prepared_success: AtomicBool::new(false),
            plan,
            registry: Arc::downgrade(registry),
            progress: OnceLock::new(),
            generation: OnceLock::new(),
            terminal_metadata: OnceLock::new(),
            projection: StateMutex::new(ProjectionSlot {
                value: None,
                borrowed: false,
                installed: false,
                terminal_taken: false,
            }),
            terminal_started: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            resources: StateMutex::new(super::request_workers::RequestResources::default()),
        })
    }

    pub(crate) fn bind_generation_owner(&self, owner: &Arc<crate::compute_control::Owner>, id: u64) -> NativeResult<()> {
        self.generation.set((Arc::downgrade(owner), id))
            .map_err(|_| DataFlowError::Invalid("generation owner already bound".into()))
    }

    pub(crate) fn record_numerical_failure(&self, diagnostic: &str) -> NativeResult<()> {
        let (owner, id) = self.generation.get().ok_or_else(||
            DataFlowError::Quarantined("numerical failure has no original generation owner".into()))?;
        let owner = owner.upgrade().ok_or_else(||
            DataFlowError::Quarantined("original generation owner disappeared".into()))?;
        owner.record_numerical_failure(*id, self, diagnostic)
    }

    /// Caller must first join the original input receipt and confirm physical
    /// completion. Preserve its typed failure tree on the original admission
    /// Entry; neither diagnostic text nor this method proves an IO fence.
    pub(crate) fn record_settled_input_failure(&self,failure:&crate::sequence_cleanup::Failure)->NativeResult<()> {
        let (owner,id)=self.generation.get().ok_or_else(||DataFlowError::Quarantined("input failure has no original generation owner".into()))?;
        let owner=owner.upgrade().ok_or_else(||DataFlowError::Quarantined("original generation owner disappeared".into()))?;
        owner.record_settled_input_failure(*id,self,failure)
    }
    pub(crate) fn settled_input_failure_diagnostic_owned(&self)->NativeResult<Option<String>> {
        let (owner,id)=self.generation.get().ok_or_else(||DataFlowError::Quarantined("input diagnostic has no original generation owner".into()))?;
        let owner=owner.upgrade().ok_or_else(||DataFlowError::Quarantined("original generation owner disappeared".into()))?;
        owner.settled_input_failure_diagnostic(*id,self)
    }
    pub(crate) fn atomic_group(&self)->NativeResult<Option<(String,String)>> {
        let (owner,id)=self.generation.get().ok_or_else(||DataFlowError::Quarantined("atomic group has no original generation owner".into()))?;
        let owner=owner.upgrade().ok_or_else(||DataFlowError::Quarantined("original generation owner disappeared".into()))?;
        owner.request_atomic_group(*id,self)
    }

    /// Read the same original Entry; no failure/cancel mirror is retained here.
    pub(crate) fn generation_unsuccessful_owned(&self)->NativeResult<bool> {
        let (owner,id)=self.generation.get().ok_or_else(||DataFlowError::Quarantined("terminal checkpoint lacks original generation owner".into()))?;
        let owner=owner.upgrade().ok_or_else(||DataFlowError::Quarantined("original generation owner disappeared".into()))?;
        owner.request_unsuccessful_owned(*id,self)
    }

    /// Bind once, before the accepted preparation is first polled. Numerical
    /// adapters obtain the same loop's compute-host proof through this state.
    pub(crate) fn bind_progress(&self, progress: NativeProgress) -> PyResult<()> {
        self.bind_progress_owned(progress)
            .map_err(crate::client::error)
    }
    pub(crate) fn bind_progress_owned(&self, progress: NativeProgress) -> NativeResult<()> {
        self.progress.set(progress).map_err(|_| {
            DataFlowError::Invalid(("request notification loop was already bound").into())
        })
    }

    pub(crate) fn progress(&self) -> PyResult<NativeProgress> {
        self.progress_owned().map_err(crate::client::error)
    }
    pub(crate) fn progress_owned(&self) -> NativeResult<NativeProgress> {
        self.progress.get().cloned().ok_or_else(||DataFlowError::Stale("request has no original control notification loop".into()))
    }

    pub(crate) fn save_terminal_metadata_owned(
        &self,
        metadata: serde_json::Value,
    ) -> NativeResult<()> {
        if !self.is_retired() {
            return Err(DataFlowError::Busy(
                "terminal metadata requires physical retirement".into(),
            ));
        }
        self.terminal_metadata
            .set(metadata)
            .map_err(|_| DataFlowError::Invalid("terminal metadata was already recorded".into()))
    }

    pub(crate) fn terminal_metadata_owned(&self) -> NativeResult<serde_json::Value> {
        self.terminal_metadata.get().cloned().ok_or_else(|| {
            DataFlowError::Quarantined("retired request has no confirmed terminal metadata".into())
        })
    }

    /// Original batch/stream admission, before invoking numerical forward.
    /// This is independent of whether output was later accepted. A failed
    /// numerical consumer can still require the original private-writer fence.
    pub(crate) fn begin_compute(&self) -> PyResult<()> {self.begin_compute_owned().map_err(crate::client::error)}
    pub(crate) fn begin_compute_owned(&self) -> NativeResult<()> {
        let accepted = {
            let _slot = self.projection.lock();
            if self.compute_admission_closed() || !self.preparation_succeeded() {
                false
            } else {
                self.compute_started.store(true, Ordering::Release);
                true
            }
        };
        if accepted {
            Ok(())
        } else {
            Err(DataFlowError::Busy(
                "request compute admission is closed or not prepared".into(),
            ))
        }
    }

    /// Exact numerical-consumer boundary; this does not publish or acknowledge
    /// any pages. The original worker validates its cursor and real stream.
    pub(crate) fn record_compute_end(&self, end: usize) -> PyResult<()> {self.record_compute_end_owned(end).map_err(crate::client::error)}
    pub(crate) fn record_compute_end_owned(&self, end: usize) -> NativeResult<()> {
        let update = {
            let _slot = self.projection.lock();
            if self.compute_admission_closed() {
                None
            } else {
                let result =
                    self.accepted_end
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |prior| {
                            (end >= prior).then_some(end)
                        });
                Some(result)
            }
        };
        match update {
            None => Err(DataFlowError::Busy("request compute admission is closed".into())),
            Some(Err(_)) => Err(DataFlowError::Invalid(
                "request compute cursor cannot rewind".into(),
            )),
            Some(Ok(_)) => Ok(()),
        }
    }

    pub(crate) fn preparation_succeeded(&self) -> bool {
        self.prepared_success.load(Ordering::Acquire)
    }
    pub(crate) fn preparation_confirmed(&self) {
        self.prepared_success.store(true, Ordering::Release);
    }

    /// Failure observation only. This flag never proves physical completion
    /// and cannot authorize releasing a grant, claim or publication receipt.
    pub(crate) fn compute_unknown(&self) -> Option<String> {
        self.resources.lock().forward.completion_unknown()
    }

    pub(crate) fn ensure_completion_confirmed(&self) -> PyResult<()> {
        self.ensure_completion_confirmed_owned()
            .map_err(crate::client::error)
    }
    pub(crate) fn ensure_completion_confirmed_owned(&self) -> NativeResult<()> {
        self.resources
            .lock()
            .forward
            .ensure_completion_confirmed_owned()
    }
    pub(crate) fn ensure_completion_confirmed_failure(
        &self,
    ) -> Result<(), crate::sequence_cleanup::Failure> {
        self.resources
            .lock()
            .forward
            .ensure_completion_confirmed_failure()
    }
    #[cfg(test)]
    pub(crate) async fn resources_changed_for_test(&self) {
        let registry = self.registry.upgrade().expect("live original test registry");
        registry.changed.notified().await;
    }

    pub(crate) fn notify_resources_changed_owned(&self) {
        if let Some(registry) = self.registry.upgrade() {
            registry.changed.notify_waiters();
        }
    }

    pub(crate) fn accepted_end(&self) -> usize {
        self.accepted_end.load(Ordering::Acquire)
    }
    pub(crate) fn compute_started(&self) -> bool {
        self.compute_started.load(Ordering::Acquire)
    }

    pub(crate) fn retain_worker(&self, worker: super::request_workers::RequestWorker) -> usize {
        let mut resources = self.resources.lock();
        let slot = resources.workers.len();
        resources.workers.push(worker);
        slot
    }

    /// Numerical engine table projected from the same original native guards.
    /// This cached immutable layout does not grant another mapping or lease.
    pub(crate) fn token_slots(&self) -> Vec<u32> {
        self.resources
            .lock()
            .token_slots
            .as_ref()
            .unwrap_or(&self.plan.slots)
            .clone()
    }

    pub(crate) fn set_worker_placement(
        &self,
        slot: usize,
        placements: Arc<crate::forward_handoff::PlacementReceipt>,
        slots: Vec<u32>,
        full_token_slots: Option<Vec<u32>>,
    ) -> PyResult<()> {
        self.set_worker_placement_owned(slot, placements, slots, full_token_slots)
            .map_err(crate::client::error)
    }
    pub(crate) fn set_worker_placement_owned(
        &self,
        slot: usize,
        placements: Arc<crate::forward_handoff::PlacementReceipt>,
        slots: Vec<u32>,
        full_token_slots: Option<Vec<u32>>,
    ) -> NativeResult<()> {
        let mut resources = self.resources.lock();
        if let Some(full_slots) = full_token_slots {
            if resources
                .token_slots
                .as_ref()
                .is_some_and(|prior| *prior != full_slots)
            {
                return Err(DataFlowError::Invalid(
                    ("independent token writers require separate engine tables").into(),
                ));
            }
            resources.token_slots = Some(full_slots);
        }
        let worker = resources.workers.get_mut(slot).ok_or_else(|| {
            DataFlowError::Invalid(("original worker ledger slot missing").into())
        })?;
        worker.placements = Some(placements);
        worker.rows = slots.len();
        worker.slots = slots.into();
        Ok(())
    }

    pub(crate) fn set_worker_activation(
        &self,
        slot: usize,
        activation: crate::forward_handoff::WorkerActivation,
    ) -> PyResult<()> {
        self.set_worker_activation_owned(slot, activation)
            .map_err(crate::client::error)
    }
    pub(crate) fn set_worker_activation_owned(
        &self,
        slot: usize,
        activation: crate::forward_handoff::WorkerActivation,
    ) -> NativeResult<()> {
        let mut resources = self.resources.lock();
        let worker = resources.workers.get_mut(slot).ok_or_else(|| {
            DataFlowError::Invalid(("original worker ledger slot missing").into())
        })?;
        if worker.activation.is_some() {
            return Err(DataFlowError::Busy(
                ("original worker activation already accepted").into(),
            ));
        }
        worker.activation = Some(activation);
        Ok(())
    }

    pub(crate) fn retain_activation(&self, view: crate::forward::PreparedForwardView) {
        self.resources.lock().activations.push(view);
    }

    /// Install only unexposed numerical projections after original preparation.
    /// A failed preparation leaves its partial ledger on the same real anchors;
    /// terminal drain then has no numerical projection to clear or claim to drop.
    pub(crate) fn install_projection(&self, projection: PreparedRequestProjection) -> PyResult<()> {
        self.install_projection_owned(projection)
            .map_err(crate::client::error)
    }
    pub(crate) fn install_projection_owned(
        &self,
        projection: PreparedRequestProjection,
    ) -> NativeResult<()> {
        if !std::ptr::eq(projection.plan(), self.plan.as_ref()) {
            return Err(DataFlowError::Invalid(
                ("request projection belongs to another typed plan").into(),
            ));
        }
        let mut slot = self.projection.lock();
        // The already accepted preparation may finish after cancellation has
        // closed compute admission. Only its original owner can consume the
        // full result before taking terminal projection; no late compute borrow
        // is admitted by installing this cleanup-only prepared ledger.
        if slot.terminal_taken || slot.installed || slot.borrowed {
            return Err(DataFlowError::Busy(
                ("request projection cannot be installed in this phase").into(),
            ));
        }
        slot.value = Some(projection);
        slot.installed = true;
        Ok(())
    }

    pub(crate) fn compute_admission_closed(&self) -> bool {
        self.terminal_started.load(Ordering::Acquire)
    }

    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    /// Move the projection out while invoking Tensor/Python operations. Neither
    /// Python nor a Python finalizer runs under a Registry/projection lock.
    /// Drop restores it, including on errors, to the same original anchors.
    pub(crate) fn borrow(self: &Arc<Self>) -> PyResult<ProjectionBorrow> {
        self.borrow_owned().map_err(crate::client::error)
    }
    pub(crate) fn borrow_owned(self: &Arc<Self>) -> NativeResult<ProjectionBorrow> {
        if self.terminal_started.load(Ordering::Acquire) {
            return Err(DataFlowError::Busy(
                ("request projection is in terminal drain").into(),
            ));
        }
        let mut slot = self.projection.lock();
        // Recheck after locking against terminal admission.
        if self.terminal_started.load(Ordering::Acquire) {
            return Err(DataFlowError::Busy(
                ("request projection is in terminal drain").into(),
            ));
        }
        if !slot.installed || slot.borrowed {
            return Err(DataFlowError::Busy(
                ("request projection is not prepared or is borrowed").into(),
            ));
        }
        let projection = slot.value.take().expect("installed request projection");
        slot.borrowed = true;
        Ok(ProjectionBorrow {
            owner: self.clone(),
            projection: Some(projection),
        })
    }

    /// Only the original numerical ABI's terminal cleanup command may take
    /// this projection after compute admission closes. It grants no compute,
    /// IO or publication permission; its sole operation is clearing Tensor
    /// projections and returning this exact borrow to the original owner.
    /// Borrow the projection for an already-admitted overlap sample writeback
    /// inside `consume_request_result` (which runs on the compute thread after
    /// `copy_done.synchronize()` and before `terminal_taken`).
    pub(crate) fn borrow_for_deferred_sample_owned(
        self: &Arc<Self>,
    ) -> NativeResult<ProjectionBorrow> {
        let mut slot = self.projection.lock();
        if !slot.installed || slot.borrowed || slot.terminal_taken {
            return Err(DataFlowError::Busy(
                "deferred sample projection is borrowed or retired".into(),
            ));
        }
        let projection = slot.value.take().expect("installed request projection");
        slot.borrowed = true;
        Ok(ProjectionBorrow {
            owner: self.clone(),
            projection: Some(projection),
        })
    }

    pub(crate) fn borrow_terminal_numeric_owned(
        self: &Arc<Self>,
    ) -> NativeResult<ProjectionBorrow> {
        let mut slot = self.projection.lock();
        if !self.compute_admission_closed() || slot.borrowed || slot.terminal_taken {
            return Err(DataFlowError::Busy(
                "terminal numerical cleanup is not paired".into(),
            ));
        }
        let projection = slot.value.take();
        slot.borrowed = true;
        Ok(ProjectionBorrow {
            owner: self.clone(),
            projection,
        })
    }

    /// Only the original NativeComputeControl terminal task calls this, after
    /// that owner accepts terminal work. This is an exclusive projection move,
    /// not a second terminal receipt. Other cancellation/terminal observers join
    /// the original owner's receipt; they never call this per resource anchor.
    /// Failure or dropped observation does not reopen compute admission.
    pub(crate) fn close_compute_admission(&self) {
        let _slot = self.projection.lock();
        self.terminal_started.store(true, Ordering::Release);
    }

    /// Serialize original-owner attachment with terminal admission. The closure
    /// is native local metadata only: no Python call, IO or resource destructor.
    pub(crate) fn mount_if_open<T>(&self, mount: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
        let _slot = self.projection.lock();
        if self.compute_admission_closed() {
            return Err(NativeBusy::new_err("request compute admission is closed"));
        }
        mount()
    }

    /// Same original admission lock for native-to-native resource consumers.
    /// Errors remain typed; the closure must not call Python or perform IO.
    pub(crate) fn mount_if_open_owned<T>(
        &self,
        mount: impl FnOnce() -> NativeResult<T>,
    ) -> NativeResult<T> {
        let _slot = self.projection.lock();
        if self.compute_admission_closed() {
            return Err(DataFlowError::Busy(
                "request compute admission is closed".into(),
            ));
        }
        mount()
    }

    /// Await only the return of an already accepted local projection borrow.
    /// Uses the original Registry notification, not a new timer/port/executor.
    /// The accepting control owner must close admission before scheduling this
    /// Future; this repeated close also protects direct native callers.
    pub(crate) async fn take_terminal_projection(self: &Arc<Self>) -> PyResult<TerminalProjection> {
        self.take_terminal_projection_owned()
            .await
            .map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) async fn take_terminal_projection_owned(
        self: &Arc<Self>,
    ) -> Result<TerminalProjection, crate::sequence_cleanup::Failure> {
        self.close_compute_admission();
        // Accepted work is rooted by the original control owner. This weak
        // notification edge neither keeps a second owner nor masks its loss.
        let registry = self.registry.upgrade().ok_or_else(|| {
            DataFlowError::Quarantined(
                ("original request registry closed before terminal projection drain").into(),
            )
        })?;
        loop {
            let changed = registry.changed.notified();
            let mut changed = std::pin::pin!(changed);
            changed.as_mut().enable();
            if let Some(failure) = self.resources.lock().forward.terminal_copy_failure_owned() {
                return Err((failure).into());
            }
            // Numerical output/state planes can exist without any input
            // materialization. Their original ledger references participate in
            // the SAME return fence as the projection's Torch containers.
            let numerical_pending=self.resources.lock().forward.has_terminal_numerical_projection();
            let taken = {
                let mut slot = self.projection.lock();
                if slot.terminal_taken {
                    return Err((DataFlowError::Busy(
                        ("request terminal projection already taken").into(),
                    ))
                    .into());
                }
                if numerical_pending || slot.borrowed
                    || slot
                        .value
                        .as_ref()
                        .is_some_and(|projection| projection.has_compute_views())
                {
                    None
                } else {
                    slot.terminal_taken = true;
                    slot.borrowed = true;
                    Some(slot.value.take())
                }
            };
            if let Some(projection) = taken {
                return Ok(TerminalProjection {
                    borrowed: ProjectionBorrow {
                        owner: self.clone(),
                        projection,
                    },
                    cleared: false,
                    claims_released: false,
                });
            }
            changed.await;
        }
    }
}

pub(crate) struct ProjectionBorrow {
    owner: Arc<PreparedRequestState>,
    projection: Option<PreparedRequestProjection>,
}
impl ProjectionBorrow {
    pub(crate) async fn prepare_history_owned(
        &mut self,
        names: &[String],
        range: std::ops::Range<usize>,
    ) -> super::request_binding::history::HistoryPreparationOutcome {
        let owner = self.owner.clone();
        self.projection()
            .prepare_history_owned(&owner, names, range)
            .await
    }
    pub(crate) fn projection(&mut self) -> &mut PreparedRequestProjection {
        self.projection.as_mut().expect("live projection borrow")
    }

    pub(crate) fn clear_terminal_numeric(&mut self, py: Python<'_>) -> PyResult<()> {
        self.owner
            .ensure_completion_confirmed_failure()
            .map_err(crate::sequence_cleanup::Failure::into_python)?;
        if !self.owner.compute_admission_closed() {
            return Err(PyValueError::new_err(
                "numeric terminal cleanup requires closed compute admission",
            ));
        }
        if let Some(projection) = &mut self.projection {
            projection.clear_compute_views(py)?;
        }
        Ok(())
    }
}
impl Drop for ProjectionBorrow {
    fn drop(&mut self) {
        let projection = self.projection.take();
        {
            let mut slot = self.owner.projection.lock();
            debug_assert!(slot.borrowed && slot.value.is_none());
            slot.value = projection;
            slot.borrowed = false;
        }
        if let Some(registry) = self.owner.registry.upgrade() {
            registry.changed.notify_waiters();
        }
    }
}

pub(crate) struct TerminalProjection {
    borrowed: ProjectionBorrow,
    cleared: bool,
    claims_released: bool,
}
impl TerminalProjection {
    pub(crate) fn history_workspace_keys(&self) -> &[String] {
        self.borrowed
            .projection
            .as_ref()
            .map_or(&[], |projection| projection.history.keys())
    }
    /// Framework terminal never enters Python. The original numerical ABI
    /// must have cleared shared Tensor views before this local proof succeeds.
    pub(crate) fn confirm_numeric_clear_owned(
        &mut self,
    ) -> Result<(), crate::sequence_cleanup::Failure> {
        self.borrowed.owner.ensure_completion_confirmed_failure()?;
        if let Some(projection) = &mut self.borrowed.projection {
            projection.confirm_compute_views_cleared_owned()?;
        }
        self.cleared = true;
        Ok(())
    }
    /// Computation must have stopped consuming views. This only clears numeric
    /// projections: the caller next records on the actual compute stream and
    /// awaits its physical fence. Clear itself proves no physical completion.
    pub(crate) fn clear_compute_views(&mut self, py: Python<'_>) -> PyResult<()> {
        self.clear_compute_views_owned(py)
            .map_err(crate::sequence_cleanup::Failure::into_python)
    }

    /// The only Python operation here is destruction of numerical Tensor
    /// projections. Capture its diagnostic at this explicit numerical ABI;
    /// an owned framework Future never retains the Python exception.
    pub(crate) fn clear_compute_views_owned(
        &mut self,
        py: Python<'_>,
    ) -> Result<(), crate::sequence_cleanup::Failure> {
        self.borrowed.owner.ensure_completion_confirmed_failure()?;
        if !self.cleared {
            if let Some(projection) = self.borrowed.projection.as_mut() {
                projection.clear_compute_views(py).map_err(|error| {
                    DataFlowError::Quarantined(format!("numerical Tensor cleanup failed: {error}"))
                })?;
            }
            self.cleared = true;
        }
        Ok(())
    }

    /// Called by the original terminal owner only after its real compute fence
    /// succeeds. On Unknown it must not be called: dropping this receipt restores
    /// claims to the same mounted state, while terminal admission stays closed.
    pub(crate) fn release_claims_after_fence(&mut self) -> PyResult<()> {
        self.release_claims_after_fence_owned()
            .map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) fn release_claims_after_fence_owned(
        &mut self,
    ) -> Result<(), crate::sequence_cleanup::Failure> {
        self.borrowed.owner.ensure_completion_confirmed_failure()?;
        if !self.cleared {
            return Err(DataFlowError::Invalid(
                ("clear compute views before recording/joining their fence").into(),
            )
            .into());
        }
        if !self.claims_released {
            if let Some(projection) = self.borrowed.projection.as_mut() {
                let mut claims = projection.take_terminal_claims_owned()?;
                for claim in &mut claims {
                    claim.step.release();
                }
            }
            self.claims_released = true;
        }
        Ok(())
    }

    /// Original workspace retirement, worker drains and reader release must all
    /// have succeeded before this local projection can leave its real anchors.
    pub(crate) fn retirement_confirmed(self) -> PyResult<()> {
        self.retirement_confirmed_owned()
            .map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) fn retirement_confirmed_owned(
        mut self,
    ) -> Result<(), crate::sequence_cleanup::Failure> {
        self.borrowed.owner.ensure_completion_confirmed_failure()?;
        if !self.claims_released {
            return Err(DataFlowError::Invalid(
                ("request claims have not physically drained").into(),
            )
            .into());
        }
        let projection = self.borrowed.projection.take();
        self.borrowed.owner.retired.store(true, Ordering::Release);
        // Tensor finalizers and claim destructors are outside every state lock.
        drop(projection);
        Ok(())
    }
}

impl Registry {
    /// Mount on original workspace reservations, before exposing numeric views.
    /// Accepted imports/preparations already live in those original Entries;
    /// their retention does not depend on successful request projection setup.
    /// Before this mount, a failed prepare still drains the original reservation
    /// and WorkerOwner partial ledger. After this mount, a failed cohort stays
    /// anchored here until its original terminal receipt confirms cleanup.
    pub(crate) fn mount_request_workspaces(
        &self,
        keys: &[String],
        request: &Arc<PreparedRequestState>,
    ) -> PyResult<()> {
        self.mount_request_workspaces_owned(keys, request)
            .map_err(crate::client::error)
    }
    pub(crate) fn mount_request_workspaces_owned(
        &self,
        keys: &[String],
        request: &Arc<PreparedRequestState>,
    ) -> NativeResult<()> {
        request.mount_if_open_owned(|| {
            let mut entries = self.entries.lock();
            for key in keys {
                let entry = entries.get(key).ok_or_else(|| {
                    DataFlowError::Invalid(("request workspace was not prepared").into())
                })?;
                if entry.compute_payload.is_some() || entry.external_prepared.is_some() || entry.forward_keys.is_some() {
                    return Err(DataFlowError::Invalid(
                        "typed request cannot adopt a legacy compute payload or forward binding".into()));
                }
                if entry.retiring
                    || entry
                        .request_state
                        .as_ref()
                        .is_some_and(|old| !Arc::ptr_eq(old, request))
                {
                    return Err(DataFlowError::Busy(
                        ("workspace already belongs to another request projection").into(),
                    ));
                }
            }
            for key in keys {
                entries.get_mut(key).unwrap().request_state = Some(request.clone());
            }
            Ok(())
        })
    }

    /// Exact-state comparison prevents a stale terminal observer from removing
    /// an adjacent request's projection. Resource retirement is separate.
    pub(crate) fn unmount_request_workspaces(
        &self,
        keys: &[String],
        request: &Arc<PreparedRequestState>,
    ) -> PyResult<()> {
        self.unmount_request_workspaces_owned(keys, request)
            .map_err(crate::client::error)
    }
    pub(crate) fn unmount_request_workspaces_owned(
        &self,
        keys: &[String],
        request: &Arc<PreparedRequestState>,
    ) -> NativeResult<()> {
        if !request.is_retired() {
            return Err(DataFlowError::Busy(
                ("request projection has not retired").into(),
            ));
        }
        let (removed_states, removed_entries) = {
            let mut entries = self.entries.lock();
            let mut removed_states = Vec::new();
            let mut removed_entries = Vec::new();
            for key in keys {
                let Some(entry) = entries.get_mut(key) else {
                    continue;
                };
                if !entry
                    .request_state
                    .as_ref()
                    .is_some_and(|current| Arc::ptr_eq(current, request))
                {
                    continue;
                }
                removed_states.extend(entry.request_state.take());
                if entry.retiring && entry.grant.is_none() && !entry.busy {
                    removed_entries.extend(entries.remove(key));
                }
            }
            (removed_states, removed_entries)
        };
        drop(removed_states);
        drop(removed_entries);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        request_plan::WorkerBinding,
        retained_forward::{request_binding::PreparedRequestProjection, Binding, Entry},
    };

    fn empty_request(registry: &Arc<Registry>) -> Arc<PreparedRequestState> {
        let plan = Arc::new(
            RequestPlan::parse(
                serde_json::json!({"prefill_len":0}).as_object().unwrap(),
                &WorkerBinding {
                    rank: 0,
                    page_size: 64,
                    kv_pools: vec![],
                    kv_enabled: false,
                    tp_size: 1,
                    attn_tp_size: 1,
                    default_cuda_ordinal: 0,
                },
            )
            .unwrap(),
        );
        let projection = PreparedRequestProjection::claim(registry, plan.clone(), &[]).unwrap();
        let state = PreparedRequestState::new(registry, plan);
        state.install_projection(projection).unwrap();
        state
    }

    #[test]
    fn numerical_error_cannot_silently_skip_an_unbound_generation_owner() {
        let registry=Arc::new(Registry::default());
        let state=empty_request(&registry);
        assert!(matches!(state.record_numerical_failure("kernel failed"), Err(DataFlowError::Quarantined(_))));
        assert!(!state.is_retired());
    }

    fn entry() -> Entry {
        Entry {
            incarnation: Arc::new(()),
            binding: Binding {
                ordinal: 0,
                host: true,
                stream: 0,
                read_only: false,
            },
            grant: None,
            busy: false,
            preparing: false,
            retiring: false,
            forward_keys: None,
            compute_payload: None,
            external_prepared: None,
            request_state: None,
        }
    }

    #[test]
    fn typed_mount_rejects_legacy_dependencies_without_partial_attachment() {
        let registry = Arc::new(Registry::default());
        let state = empty_request(&registry);
        let keys = vec!["clean".to_owned(), "legacy".to_owned()];
        let mut legacy = entry();
        legacy.forward_keys = Some(vec![]);
        registry.entries.lock().insert(keys[0].clone(), entry());
        registry.entries.lock().insert(keys[1].clone(), legacy);
        assert!(matches!(registry.mount_request_workspaces_owned(&keys, &state), Err(DataFlowError::Invalid(_))));
        let entries = registry.entries.lock();
        assert!(entries.values().all(|entry| entry.request_state.is_none()));
        assert_eq!(entries["legacy"].forward_keys.as_ref().unwrap(), &Vec::<String>::new());
    }

    #[test]
    fn numerical_admission_is_independent_of_accepted_output_cursor() {
        let registry = Arc::new(Registry::default());
        let state = empty_request(&registry);
        state.preparation_confirmed();
        assert!(!state.compute_started());
        state.begin_compute().unwrap();
        assert!(state.compute_started());
        // Forward admission with no accepted output still retains the start
        // fact needed by terminal private-writer completion.
        assert_eq!(state.accepted_end(), 0);
        state.close_compute_admission();
        assert!(state.record_compute_end(1).is_err());
        assert!(state.begin_compute().is_err());
        assert_eq!(state.accepted_end(), 0);
        assert!(state.compute_started());
    }

    // These are local attachment/exclusion tests. Empty projections do not
    // establish any physical fence; real MM/worker tests remain separate gates.
    #[test]
    fn unstarted_rollback_removes_only_this_empty_entry_incarnation() {
        let registry = Arc::new(Registry::default());
        let fresh = entry();
        let identity = fresh.incarnation.clone();
        registry.entries.lock().insert("fresh".into(), fresh);
        registry.rollback_unstarted(vec![("fresh".into(), identity)]);
        assert!(registry.entries.lock().is_empty());

        let replaced = entry();
        let stale = replaced.incarnation.clone();
        registry.entries.lock().insert("replaced".into(), replaced);
        let current = entry();
        let identity = current.incarnation.clone();
        let removed = registry.entries.lock().insert("replaced".into(), current);
        drop(removed);
        registry.rollback_unstarted(vec![("replaced".into(), stale)]);
        assert!(Arc::ptr_eq(
            &registry.entries.lock()["replaced"].incarnation,
            &identity
        ));

        let state = empty_request(&registry);
        registry
            .entries
            .lock()
            .get_mut("replaced")
            .unwrap()
            .request_state = Some(state.clone());
        registry.rollback_unstarted(vec![("replaced".into(), identity)]);
        assert!(registry.entries.lock()["replaced"].request_state.is_some());
        // Local fixture cleanup only; no physical grant was ever installed.
        let removed = registry.entries.lock().remove("replaced");
        drop(removed);
    }

    #[test]
    fn shared_workspace_anchors_admit_only_one_terminal_projection() {
        pyo3::prepare_freethreaded_python();
        let registry = Arc::new(Registry::default());
        let keys: Vec<String> = vec!["first".into(), "second".into()];
        for key in &keys {
            registry.entries.lock().insert(key.clone(), entry());
        }
        let request = empty_request(&registry);
        registry.mount_request_workspaces(&keys, &request).unwrap();
        {
            let entries = registry.entries.lock();
            assert!(Arc::ptr_eq(
                entries["first"].request_state.as_ref().unwrap(),
                entries["second"].request_state.as_ref().unwrap()
            ));
        }
        let mut terminal =
            omni_native_runtime::task::block_on(request.take_terminal_projection()).unwrap();
        assert!(omni_native_runtime::task::block_on(request.take_terminal_projection()).is_err());
        Python::with_gil(|py| terminal.clear_compute_views(py)).unwrap();
        terminal.release_claims_after_fence().unwrap();
        terminal.retirement_confirmed().unwrap();
        registry
            .unmount_request_workspaces(&keys, &request)
            .unwrap();
        assert!(registry
            .entries
            .lock()
            .values()
            .all(|entry| entry.request_state.is_none()));
    }

    #[test]
    fn terminal_closes_admission_and_awaits_borrow_return_without_polling() {
        use std::{
            future::Future,
            sync::atomic::AtomicUsize,
            task::{Context, Poll, Wake, Waker},
        };
        struct Counter(AtomicUsize);
        impl Wake for Counter {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        pyo3::prepare_freethreaded_python();
        let registry = Arc::new(Registry::default());
        let request = empty_request(&registry);
        let borrow = request.borrow().unwrap();
        let mut terminal = Box::pin(request.take_terminal_projection());
        let counter = Arc::new(Counter(AtomicUsize::new(0)));
        let waker = Waker::from(counter.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(terminal.as_mut().poll(&mut cx).is_pending());
        assert!(request.borrow().is_err());
        assert_eq!(counter.0.load(Ordering::Relaxed), 0);
        drop(borrow);
        assert_eq!(counter.0.load(Ordering::Relaxed), 1);
        let taken = match terminal.as_mut().poll(&mut cx) {
            Poll::Ready(Ok(taken)) => taken,
            _ => panic!("original Registry notification did not complete projection take"),
        };
        drop(taken);
        // Dropped terminal observation proves no physical completion. Original
        // owner retains this state and the computation admission remains shut.
        assert!(!request.is_retired());
        assert!(request.projection.lock().value.is_some());
        assert!(request.borrow().is_err());
        assert!(omni_native_runtime::task::block_on(request.take_terminal_projection()).is_err());
    }

    #[test]
    fn mount_conflict_is_atomic_and_stale_terminal_cannot_remove_adjacent_request() {
        pyo3::prepare_freethreaded_python();
        let registry = Arc::new(Registry::default());
        let keys: Vec<String> = vec!["first".into(), "second".into()];
        for key in &keys {
            registry.entries.lock().insert(key.clone(), entry());
        }
        let old = empty_request(&registry);
        let next = empty_request(&registry);
        registry.mount_request_workspaces(&keys[1..], &old).unwrap();
        assert!(registry.mount_request_workspaces(&keys, &next).is_err());
        assert!(registry.entries.lock()["first"].request_state.is_none());
        let mut terminal =
            omni_native_runtime::task::block_on(old.take_terminal_projection()).unwrap();
        Python::with_gil(|py| terminal.clear_compute_views(py)).unwrap();
        terminal.release_claims_after_fence().unwrap();
        terminal.retirement_confirmed().unwrap();
        registry.unmount_request_workspaces(&keys, &old).unwrap();
        registry.mount_request_workspaces(&keys, &next).unwrap();
        registry.unmount_request_workspaces(&keys, &old).unwrap();
        assert!(registry
            .entries
            .lock()
            .values()
            .all(|entry| Arc::ptr_eq(entry.request_state.as_ref().unwrap(), &next)));
    }
    #[test]
    fn confirmed_local_projection_cleanup_disconnects_all_original_anchors() {
        pyo3::prepare_freethreaded_python();
        for preparation_succeeded in [false, true] {
            let registry = Arc::new(Registry::default());
            let keys = vec!["first".to_string(), "second".to_string()];
            for key in &keys {
                registry.entries.lock().insert(key.clone(), entry());
            }
            let request = if preparation_succeeded {
                empty_request(&registry)
            } else {
                // A failed preparation can have a plan mounted before any
                // numerical projection/claim is installed. This local fixture
                // has no IO; real known-failure cleanup needs the MM gate.
                let plan = empty_request(&registry).plan.clone();
                PreparedRequestState::new(&registry, plan)
            };
            let weak_request = Arc::downgrade(&request);
            let weak_registry = Arc::downgrade(&registry);
            registry.mount_request_workspaces(&keys, &request).unwrap();
            assert_eq!(Arc::strong_count(&request), 3);
            let mut terminal =
                omni_native_runtime::task::block_on(request.take_terminal_projection()).unwrap();
            Python::with_gil(|py| terminal.clear_compute_views(py)).unwrap();
            terminal.release_claims_after_fence().unwrap();
            terminal.retirement_confirmed().unwrap();
            registry
                .unmount_request_workspaces(&keys, &request)
                .unwrap();
            assert_eq!(Arc::strong_count(&request), 1);
            // The notify backlink alone must not retain the Registry, even
            // while a drained numeric projection handle remains observable.
            drop(registry);
            assert!(weak_registry.upgrade().is_none());
            drop(request);
            assert!(weak_request.upgrade().is_none());
        }
    }
}
