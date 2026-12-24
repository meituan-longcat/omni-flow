//! Typed preparation work submitted by the original compute control owner.
//! This owns no executor, MM scope or terminal receipt. All accepted resources
//! are anchored on the original Registry/WorkerOwner before their IO is polled.
use super::{
    request_binding::{PreparedRequestProjection, ResolvedWorkspaceBinding},
    request_state::PreparedRequestState,
    WorkspacePreparation,
};
use crate::request_plan::RequestPlan;
use omni_flow_data_flow_v2::types::DataFlowError;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::Arc;

pub(crate) struct RequestPreparation {
    state: Arc<PreparedRequestState>,
    registry: Arc<super::Registry>,
    workspaces: Vec<WorkspacePreparation>,
    bindings: Vec<ResolvedWorkspaceBinding>,
    client: Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    completions: Arc<crate::completion::Worker>,
    owners: Option<(
        crate::forward_handoff::WorkerFactory,
        super::request_workers::ComputeContext,
    )>,
}

pub(crate) struct PreparedRequestOutcome {
    pub(crate) state: Arc<PreparedRequestState>,
    pub(crate) errors: Vec<crate::sequence_cleanup::Failure>,
}

impl RequestPreparation {
    pub(crate) fn state(&self) -> Arc<PreparedRequestState> {
        self.state.clone()
    }
    pub(crate) fn with_owners_owned(
        mut self,
        factory: crate::forward_handoff::WorkerFactory,
        context: Option<super::request_workers::ComputeContext>,
    ) -> Self {
        if let Some(context) = context {
            self.state.resources.lock().context = Some(context);
            self.owners = Some((factory, context));
        }
        self
    }

    pub(crate) fn capture_owned(
        registry: &Arc<super::Registry>,
        client: &Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
        completions: &Arc<crate::completion::Worker>,
        plan: Arc<RequestPlan>,
        bindings: Vec<ResolvedWorkspaceBinding>,
    ) -> omni_flow_data_flow_v2::types::Result<Self> {
        if bindings.len() != plan.workspaces.len() {
            return Err(DataFlowError::Invalid(
                ("workspace binding count differs from typed request plan").into(),
            ));
        }
        for (binding, workspace) in bindings.iter().zip(&plan.workspaces) {
            binding.validate_owned(workspace)?;
        }
        let state = PreparedRequestState::new(registry, plan);
        let workspace_bindings = state
            .plan
            .workspaces
            .iter()
            .zip(&bindings)
            .map(|(workspace, binding)| {
                Ok((
                    serde_json::to_string(&workspace.capabilities)?,
                    binding.ordinal,
                    binding.host,
                    binding.stream,
                    binding.read_only,
                ))
            })
            .collect::<omni_flow_data_flow_v2::types::Result<Vec<_>>>()?;
        let workspaces =
            super::reserve_workspaces_owned(registry, client, completions, workspace_bindings)?;
        let keys = workspaces
            .iter()
            .flat_map(|preparation| preparation.step.keys.iter().cloned())
            .collect::<Vec<_>>();
        if let Err(error) = registry.mount_request_workspaces_owned(&keys, &state) {
            let created = workspaces
                .iter()
                .flat_map(|preparation| preparation.created.clone())
                .collect();
            drop(workspaces); // no IO was polled; release original reservations
            registry.rollback_unstarted(created);
            return Err(error);
        }
        Ok(Self {
            state,
            registry: registry.clone(),
            workspaces,
            bindings,
            client: client.clone(),
            completions: completions.clone(),
            owners: None,
        })
    }

    pub(crate) async fn run_owned(self) -> PreparedRequestOutcome {
        // Every import is awaited even if another sibling fails. Original
        // Entries preserve partial imports and their real terminal ledger.
        let mut work: Vec<super::request_workers::RequestWork> = self
            .workspaces
            .into_iter()
            .map(|workspace| Box::pin(workspace.run_owned()) as super::request_workers::RequestWork)
            .collect();
        if let Some((factory, compute)) = self.owners {
            work.extend(super::request_workers::worker_work(
                self.state.clone(),
                factory.clone(),
                compute,
            ));
            if !self.state.plan.activation_capabilities.is_empty() {
                let state = self.state.clone();
                let context = factory.attach_context(compute.ordinal, compute.host);
                work.push(Box::pin(async move {
                    crate::sequence_cleanup::Failure::combine(
                        "activation preparation failed",
                        super::request_workers::prepare_activations(state, context, compute).await,
                        false,
                    )
                }));
            }
        }
        // Same request-wide bounded collector as original preparation: sibling
        // groups do not introduce independent outer concurrency budgets.
        let mut errors = omni_native_runtime::task::collect_bounded(
            work,
            std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap(),
        )
        .await
        .into_iter()
        .filter_map(Result::err)
        .collect::<Vec<_>>();
        if errors.is_empty() {
            match PreparedRequestProjection::claim_owned(
                &self.registry,
                self.state.plan.clone(),
                &self.bindings,
            ) {
                Ok(mut projection) => {
                    projection
                        .history
                        .bind_io(super::request_binding::history::HistoryIo {
                            registry: self.registry.clone(),
                            client: self.client.clone(),
                            completions: self.completions.clone(),
                        });
                    if let Err(error) = self.state.install_projection_owned(projection) {
                        errors.push(error.into());
                    }
                }
                Err(error) => errors.push(error.into()),
            }
        }
        if errors.is_empty() {
            self.state.preparation_confirmed();
        }
        PreparedRequestOutcome {
            state: self.state,
            errors,
        }
    }
}

/// A thin numerical projection handle. Its Arc refers to state already mounted
/// on original resource owners; it is never the resource lifetime authority.
#[pyclass(name = "NativePreparedRequest")]
pub(crate) struct NativePreparedRequest {
    pub(crate) state: Arc<PreparedRequestState>,
}
#[pymethods]
impl NativePreparedRequest {
    /// Local projection of the original active writer, never legacy Python spans.
    fn preserves_resource_group(&self,py:Python<'_>,group:&str)->PyResult<bool> {
        py.without_gil(|| {
            if self.state.compute_admission_closed() || !self.state.preparation_succeeded() {
                return Err(crate::client::NativeBusy::new_err("request compute admission is closed or not prepared"));
            }
            crate::forward_handoff::request_batch::preserves_group(&self.state,group)
        })
    }
    fn state_slots(&self,py:Python<'_>,group:&str)->PyResult<(Vec<usize>,Vec<usize>)> {
        py.without_gil(||crate::forward_handoff::request_batch::state_slot_geometry(&self.state,group))
    }
    fn window_slots(&self,py:Python<'_>,group:&str)->PyResult<(Vec<usize>,Vec<String>)> {
        py.without_gil(||crate::forward_handoff::request_batch::window_slots(&self.state,group))
    }
    /// Numerical engine coordinates only; the original state owns resources.
    #[getter]
    fn token_slots(&self) -> Vec<u32> {
        self.state.token_slots()
    }

    #[getter]
    fn accepted_end(&self) -> usize {
        self.state.accepted_end()
    }

    /// Read-only staged-preload routing coordinates for forward layer-wise
    /// streaming: returns `(owner_epoch, owner_id, request_id, prefill_len,
    /// page_ids)` from the primary publishable KV writer, or `None` if this
    /// request has no publishable KV pages. Grants no lease or IO capability.
    fn staged_preload_coordinates(&self) -> Option<(u64, u64, u64, usize, usize, Vec<u64>)> {
        let writer = self.state.plan.writers.iter().find(|w| w.publishable)?;
        let ticket: serde_json::Value = serde_json::from_str(&writer.original_ticket).ok()?;
        let owner = ticket.get("owner")?;
        let epoch = owner.get("epoch")?.as_u64()?;
        let owner_id = owner.get("id")?.as_u64()?;
        let request = ticket.get("request")?.as_u64()?;
        if epoch == 0 || owner_id == 0 || request == 0 {
            return None;
        }
        let mut page_ids: Vec<u64> = self
            .state
            .plan
            .metadata
            .get("page_ids")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_u64()).collect())
            .unwrap_or_default();
        if self.state.plan.publish_final_tail {
            if let Some(tail_id) = self.state.plan.final_tail_page_id {
                page_ids.push(tail_id);
            }
        }
        if page_ids.is_empty() {
            return None;
        }
        Some((
            epoch,
            owner_id,
            request,
            self.state.plan.prefix_len,
            self.state.plan.prefill_len,
            page_ids,
        ))
    }

    /// Plain business/model parameters only. Resource capabilities and IO
    /// ledgers remain on this exact native state; they never re-enter Python.
    pub(crate) fn compute_parameters(
        &self,
        py: Python<'_>,
        model_input_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        // Filter native authority before cloning/projecting business values.
        // Checkpoint staging still lives in the original typed request plan;
        // its owner/request/stream capability must never return to the model
        // parameter dictionary for a Python lifecycle adapter to consume.
        let values = self.state.plan.metadata.iter().filter(|(key, _)| {
            !matches!(key.as_str(), "history_read" | "history_read_by_rank" |
                "history_write" | "history_read_descriptors" | "native_state_restore" |
                "native_checkpoint_staging")
        }).map(|(key, value)|(key.clone(), value.clone())).collect();
        let result = crate::value::object(py, &values)?;
        result.set_item("slots", self.state.token_slots())?;
        result.set_item("prefix_len", self.state.plan.prefix_len)?;
        result.set_item("prefill_len", self.state.plan.prefill_len)?;
        result.set_item("input_start_len", self.state.plan.input_range.start)?;
        result.set_item("input_end_len", self.state.plan.input_range.end)?;
        if values.contains_key("native_model_input_ids_field") {
            validate_model_input_ids(model_input_ids, self.state.plan.prefill_len)?;
            result.set_item("native_model_input_ids", model_input_ids)?;
        }
        Ok(result.into_any().unbind())
    }
}

// Empty CPython arrays may expose a sentinel pointer with no i64 alignment.
// Recognize only the immutable built-in type contract, never reinterpret an
// arbitrary exporter's failure or substitute a copied Python scalar list.
pub(crate) fn is_empty_native_id_array(ids: &Bound<'_, PyAny>) -> PyResult<bool> {
    static ARRAY_TYPE: pyo3::sync::GILOnceCell<Py<PyAny>> = pyo3::sync::GILOnceCell::new();
    let py = ids.py();
    let array_type = ARRAY_TYPE.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        Ok(py.import("array")?.getattr("array")?.unbind())
    })?;
    Ok(ids.get_type().is(array_type.bind(py))
        && ids.getattr("typecode")?.extract::<String>()? == "q"
        && ids.len()? == 0)
}

// SGLang transport and numerical Req use native-endian array('q'); keep
// that original storage rather than expanding it into Python scalar lists.
// Lists/tuples remain valid for numerical adapters that already provide them.
fn validate_model_input_ids(ids: &Bound<'_, PyAny>, expected: usize) -> PyResult<()> {
    use pyo3::types::{PyList, PyTuple};
    if !(ids.is_instance_of::<PyList>() || ids.is_instance_of::<PyTuple>() || is_empty_native_id_array(ids)?) {
        // Preserve exporter exceptions, including unconfirmed native IO, on
        // the original preparation failure path; do not turn them into a
        // harmless schema refusal that could authorize premature cleanup.
        let buffer = pyo3::buffer::PyBuffer::<i64>::get(ids)?;
        let format = buffer.format().to_bytes();
        if buffer.dimensions() != 1 || !buffer.is_c_contiguous()
            || (matches!(format.first(), Some(b'>' | b'!')) && cfg!(target_endian="little"))
            || (format.first() == Some(&b'<') && cfg!(target_endian="big")) {
            return Err(PyValueError::new_err("scheduler model IDs require a contiguous one-dimensional native int64 buffer"));
        }
    }
    if ids.len()? != expected {
        return Err(PyValueError::new_err("scheduler model IDs differ from the logical prompt length"));
    }
    Ok(())
}

/// Close one typed workspace cohort after its complete accepted preparation
/// receipt and synchronous numerical consumer have returned. Claims and views
/// remain on the original Registry on every uncertain record/wait/close path.
pub(crate) async fn finish_workspace_request(
    registry: Arc<super::Registry>,
    client: Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    state: Arc<PreparedRequestState>,
) -> PyResult<bool> {
    let outcome = finish_workspace_request_owned(registry, client, state, false)
        .await
        .map_err(crate::sequence_cleanup::Failure::into_python)?;
    crate::sequence_cleanup::Failure::combine(
        "worker completed with failures",
        outcome.publication_failures,
        false,
    )
    .map_err(crate::sequence_cleanup::Failure::into_python)?;
    Ok(outcome.cancelled)
}
pub(crate) struct WorkspaceTerminalOutcome {
    pub(crate) cancelled: bool,
    pub(crate) publication_errors: Vec<String>,
    pub(crate) publication_failures: Vec<crate::sequence_cleanup::Failure>,
}
fn push_unique_publication_failures(
    messages: &mut Vec<String>,
    failures: &mut Vec<crate::sequence_cleanup::Failure>,
    incoming: impl IntoIterator<Item = crate::sequence_cleanup::Failure>,
) {
    for failure in incoming {
        let message = failure.diagnostic_owned();
        if !messages.contains(&message) {
            messages.push(message);
            failures.push(failure);
        }
    }
}
async fn finish_workspace_request_inner_owned(
    registry: Arc<super::Registry>,
    client: Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    state: Arc<PreparedRequestState>,
    mut cancelled: bool,
    mut publication_errors: Vec<String>,
    mut publication_failures: Vec<crate::sequence_cleanup::Failure>,
) -> Result<WorkspaceTerminalOutcome, crate::sequence_cleanup::Failure> {
    use omni_flow_data_flow_v2::types::{DataFlowError, Result as NativeResult};
    use std::collections::BTreeSet;
    let mut terminal = state.take_terminal_projection_owned().await?;
    // The original borrow has returned, so it can no longer start another
    // compute copy. An unconfirmed accepted copy keeps every original owner
    // and claim intact; even clearing Tensor projections would be premature.
    state.ensure_completion_confirmed_failure()?;
    terminal.confirm_numeric_clear_owned()?;
    let mut transient = state
        .plan
        .close
        .transient
        .iter()
        .map(|cap| {
            serde_json::to_string(
                &state.plan.workspaces[cap.workspace].capabilities[cap.capability],
            )
            .map_err(DataFlowError::from)
        })
        .collect::<omni_flow_data_flow_v2::types::Result<BTreeSet<_>>>()?;
    transient.extend(terminal.history_workspace_keys().iter().cloned());
    let mut keys = state
        .plan
        .workspaces
        .iter()
        .flat_map(|workspace| &workspace.capabilities)
        .map(|cap| serde_json::to_string(cap).map_err(DataFlowError::from))
        .collect::<omni_flow_data_flow_v2::types::Result<Vec<_>>>()?;
    keys.extend(terminal.history_workspace_keys().iter().cloned());
    // Clone only original grants/actual bindings. Neither Python projections nor
    // resource destructors run under the Registry lock.
    let sources = (|| -> NativeResult<_> {
        let entries = registry.entries.lock();
        let mut sources = Vec::new();
        for key in &keys {
            let entry = entries.get(key).ok_or_else(|| {
                DataFlowError::Stale("typed request workspace disappeared".into())
            })?;
            if entry.preparing
                || !entry
                    .request_state
                    .as_ref()
                    .is_some_and(|mounted| Arc::ptr_eq(mounted, &state))
            {
                return Err(DataFlowError::Stale(
                    "typed terminal lost original workspace preparation/identity".into(),
                ));
            }
            if let Some(grant) = &entry.grant {
                sources.push((key.clone(), grant.clone(), entry.binding));
            }
        }
        Ok(sources)
    })()?;
    let mut errors = Vec::new();
    let mut waits = Vec::new();
    for (key, grant, binding) in sources {
        let retained = !transient.contains(&key);
        // Record the actual submitting stream after all numerical containers
        // were cleared. Host completion is its synchronous consumer contract;
        // the original grant still checks that no DLPack alias survives.
        let recorded = if binding.host {
            Ok(())
        } else if retained {
            grant.record_checkpoint_owned(binding.stream)
        } else {
            grant.record_owned(binding.stream)
        };
        if let Err(error) = recorded {
            errors.push(error.into());
            continue;
        }
        waits.push(async move {
            let result = if retained {
                if binding.host {
                    grant.seal_host_compute_borrow_and_wait_owned().await
                } else {
                    grant.wait_checkpoint_owned(false).await
                }
            } else {
                grant.complete_recorded_owned(binding.host).await
            };
            result.map_err(crate::sequence_cleanup::Failure::from)
        });
    }
    for result in omni_native_runtime::task::collect_bounded(
        waits,
        std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap(),
    )
    .await
    {
        if let Err(error) = result {
            errors.push(error.into());
        }
    }
    let (workers, batches, context) = {
        let resources = state.resources.lock();
        (
            resources.workers.clone(),
            resources
                .activations
                .iter()
                .map(|view| view.batch.clone())
                .collect::<Vec<_>>(),
            resources.context,
        )
    };
    // All consumers have stopped and numerical views were cleared above. Record
    // the exact activation receipt or original worker stream; no fallback IO
    // completion is invented for a failed/partially accepted preparation.
    type SettledWork = std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Vec<crate::sequence_cleanup::Failure>, crate::sequence_cleanup::Failure>> + Send>,
    >;
    let mut worker_waits: Vec<SettledWork> = Vec::new();
    let terminal_end=crate::forward_handoff::request_batch::terminal_accepted_end_owned(&state,cancelled)?;
    for worker in &workers {
        if let Some(activation) = worker
            .activation
            .as_ref()
            .filter(|_| state.preparation_succeeded())
        {
            let end = if worker.publishable {
                let first = worker.first.checked_mul(worker.page_size).ok_or_else(|| {
                    DataFlowError::Invalid(("worker terminal span overflow").into())
                })?;
                let stop = worker
                    .first
                    .checked_add(worker.rows)
                    .and_then(|end| end.checked_mul(worker.page_size))
                    .ok_or_else(|| {
                        DataFlowError::Invalid(("worker terminal span overflow").into())
                    })?;
                first.max(terminal_end.min(stop))
            } else {
                terminal_end
            };
            match activation.record_checkpoint_owned(end) {
                Ok(()) => {
                    let activation = activation.clone();
                    worker_waits.push(Box::pin(async move { activation.wait_native_settled().await }));
                }
                Err(error) => errors.push(error.into()),
            }
        } else {
            match worker.guard.record_completion_owned() {
                Ok(()) => {
                    let guard = worker.guard.clone();
                    worker_waits.push(Box::pin(async move {
                        guard.drain_native_settled(false).await.map(|(_, settled)| settled)
                    }));
                }
                Err(error) => errors.push(error.into()),
            }
        }
    }
    for batch in &batches {
        if !batch.forward_recorded_native() {
            errors.extend(
                batch
                    .record_forward_native(
                        context
                            .filter(|value| !value.host)
                            .map(|value| value.stream),
                        None,
                        false,
                    )
                    .into_iter()
                    .map(|error| crate::sequence_cleanup::Failure::from(error.into_native())),
            );
        }
        let batch = batch.clone();
        worker_waits.push(Box::pin(async move {
            crate::sequence_cleanup::Failure::combine(
                "activation physical drain failed",
                batch.close_native().await,
                false,
            )?;
            Ok(Vec::new())
        }));
    }
    for result in omni_native_runtime::task::collect_bounded(
        worker_waits,
        std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap(),
    )
    .await
    {
        match result {
            Ok(settled) => push_unique_publication_failures(
                &mut publication_errors,
                &mut publication_failures,
                settled,
            ),
            Err(error) => errors.push(error),
        }
    }
    crate::sequence_cleanup::Failure::combine(
        "typed request physical completion failed",
        errors,
        false,
    )?;
    let dependencies = state
        .resources
        .lock()
        .forward
        .take_dependencies_after_fence_owned()?;
    drop(dependencies); // all real compute/worker/activation fences joined; no lock held
    terminal.release_claims_after_fence_owned()?;
    let readers = state.plan.history.reader_capabilities();
    let transient_keys: Vec<_> = transient.iter().cloned().collect();
    let prep_succeeded = state.preparation_succeeded();
    let compute_started = state.compute_started();
    let mut cleanup_tasks: Vec<std::pin::Pin<Box<dyn std::future::Future<Output = Result<(bool, Vec<crate::sequence_cleanup::Failure>), crate::sequence_cleanup::Failure>> + Send + '_>>> = Vec::new();
    if !transient_keys.is_empty() {
        let registry = registry.clone();
        cleanup_tasks.push(Box::pin(async move {
            registry.finish_prepared_owned(transient_keys).await?;
            Ok((false, Vec::new()))
        }));
    }
    if !readers.is_empty() {
        let client = client.clone();
        cleanup_tasks.push(Box::pin(async move {
            super::release_readers_owned(client, readers).await?;
            Ok((false, Vec::new()))
        }));
    }
    let kv_lookahead = state
        .plan
        .metadata
        .get("kv_content_lookahead")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let self_retire_terminal_context = !cancelled
        && publication_errors.is_empty()
        && prep_succeeded
        && compute_started
        && !state.plan.session_hold
        && state.plan.publication_context.is_some()
        && state.plan.publish_terminal_tail
        && kv_lookahead == 0
        && !state.generation_unsuccessful_owned().unwrap_or(true);
    for worker in &workers {
        if worker.activation.is_none() || !prep_succeeded {
            let guard = worker.guard.clone();
            let need_private = !cancelled && compute_started && !worker.publishable;
            cleanup_tasks.push(Box::pin(async move {
                let mut private_cancelled = false;
                let mut settled = Vec::new();
                if need_private {
                    match guard.finish_private_settled_native().await {
                        Ok(errors) => settled.extend(errors),
                        Err(crate::sequence_cleanup::Failure::Native(error))
                            if matches!(&*error, DataFlowError::Cancelled) =>
                        {
                            private_cancelled = true;
                        }
                        Err(error) => return Err(error),
                    }
                }
                let (drained_cancelled, drain_settled) = guard.drain_native_settled(true).await?;
                settled.extend(drain_settled);
                Ok((private_cancelled || drained_cancelled, settled))
            }));
        } else if self_retire_terminal_context {
            let guard = worker.guard.clone();
            cleanup_tasks.push(Box::pin(async move {
                guard.record_completion_owned()?;
                let (drained_cancelled, drain_settled) = guard.drain_native_settled(true).await?;
                Ok((drained_cancelled, drain_settled))
            }));
        }
    }
    if let Some(limit) = std::num::NonZeroUsize::new(cleanup_tasks.len().min(crate::client::NATIVE_IO_CONCURRENCY)) {
        let mut cleanup_errors = Vec::new();
        for result in omni_native_runtime::task::collect_bounded(cleanup_tasks, limit).await {
            match result {
                Ok((was_cancelled, settled)) => {
                    cancelled |= was_cancelled;
                    push_unique_publication_failures(
                        &mut publication_errors,
                        &mut publication_failures,
                        settled,
                    );
                }
                Err(error) => cleanup_errors.push(error),
            }
        }
        crate::sequence_cleanup::Failure::combine(
            "typed request resource cleanup failed",
            cleanup_errors,
            false,
        )?;
    }
    crate::forward_handoff::request_batch::complete_terminal_checkpoint_owned(
        &state,
        cancelled || !publication_errors.is_empty(),
    )?;
    terminal.retirement_confirmed_owned()?;
    let metadata =
        crate::forward_handoff::request_batch::terminal_output_owned(&state, cancelled, &publication_errors)?;
    state.save_terminal_metadata_owned(metadata)?;
    registry.unmount_request_workspaces_owned(&keys, &state)?;
    for worker in &workers {
        worker
            .guard
            .unmount_request_owned(&state, worker.activation.as_ref())?;
    }
    for batch in &batches {
        batch.detach_retired_request_state_owned(&state)?;
    }
    let retired = {
        let mut resources = state.resources.lock();
        let mut retired = std::mem::take(&mut *resources);
        resources.forward = retired.forward.take_output_projection();
        retired
    };
    drop(retired); // native/Python numerical destructors are outside every lock
    Ok(WorkspaceTerminalOutcome {
        cancelled,
        publication_errors,
        publication_failures,
    })
}

#[cfg(test)]
mod numerical_parameters_tests {
    use super::*;
    #[test]
    fn native_model_ids_accept_empty_arrays_and_preserve_exporter_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let array = py.import("array").unwrap().getattr("array").unwrap();
            let empty = array.call1(("q",)).unwrap();
            validate_model_input_ids(&empty, 0).unwrap();
            assert!(validate_model_input_ids(&empty, 1).is_err());
            let scope = pyo3::types::PyDict::new(py);
            py.run(pyo3::ffi::c_str!("class ExportFailure:\n def __buffer__(self, flags):\n  raise RuntimeError('original input exporter failure')\nbad = ExportFailure()"),
                Some(&scope), None).unwrap();
            let error = validate_model_input_ids(&scope.get_item("bad").unwrap().unwrap(), 0).unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyRuntimeError>(py));
            assert!(error.to_string().contains("original input exporter failure"));
        });
    }

    #[test]
    fn numerical_parameters_do_not_export_checkpoint_lifecycle_authority() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let registry=Arc::new(super::super::Registry::default());
            let mut plan=RequestPlan::parse(serde_json::json!({"prefill_len":0})
                .as_object().unwrap(),&crate::request_plan::WorkerBinding {
                    rank:0,page_size:64,kv_pools:vec![],kv_enabled:false,
                    tp_size:1,attn_tp_size:1,default_cuda_ordinal:0,
                }).unwrap();
            // The original plan needs this descriptor for native staging; a
            // model parameter projection must not carry its lifecycle handles.
            plan.metadata.insert("native_checkpoint_staging".into(),
                serde_json::json!({"owner":"native-owner","request":42,"stream":"original"}));
            plan.metadata.insert("business_parameter".into(),serde_json::json!(7));
            let request=NativePreparedRequest {state:PreparedRequestState::new(&registry,Arc::new(plan))};
            let ids=py.None();
            let projected=request.compute_parameters(py,ids.bind(py)).unwrap();
            assert!(!projected.bind(py).contains("native_checkpoint_staging").unwrap());
            assert_eq!(projected.bind(py).get_item("business_parameter").unwrap().extract::<u32>().unwrap(),7);
            assert!(request.state.plan.metadata.contains_key("native_checkpoint_staging"));
        });
    }
}

/// Close only this mount's submissions. The original scheduler terminal ACK
/// includes every accepted registration and physical cleanup result. A generate
/// may have later rounds, so only its final MM finish closes the total lane.
pub(crate) async fn finish_workspace_request_owned(
    registry: Arc<super::Registry>,
    client: Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    state: Arc<PreparedRequestState>,
    cancelled: bool,
) -> Result<WorkspaceTerminalOutcome, crate::sequence_cleanup::Failure> {
    use crate::sequence_cleanup::Failure;
    let (workers, rank) = {
        let resources = state.resources.lock();
        (
            resources.workers.clone(),
            resources.context.map(|ctx| ctx.rank),
        )
    };
    let mut errors = Vec::new();
    let mut publication_errors = Vec::new();
    let mut publication_failures = Vec::new();
    let kv_lookahead = state
        .plan
        .metadata
        .get("kv_content_lookahead")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let auto_publish_terminal = !cancelled
        && !state.plan.session_hold
        && state.plan.publication_context.is_some()
        && state.plan.publish_terminal_tail
        && kv_lookahead == 0
        && state.compute_started()
        && !state.generation_unsuccessful_owned().unwrap_or(true);
    if auto_publish_terminal {
        match crate::forward_handoff::request_batch::terminal_accepted_end_owned(&state, false) {
            Ok(terminal_end) if terminal_end > 0 => {
                let mut terminal_slots = Vec::new();
                for (worker_idx, worker) in workers.iter().enumerate() {
                    if !worker.publishable || worker.page_size == 0 || worker.slots.is_empty() {
                        continue;
                    }
                    let span_stop = worker.first.saturating_add(worker.slots.len());
                    let target_stop = terminal_end.div_ceil(worker.page_size).min(span_stop);
                    let mut cursor = worker.published_stop.max(worker.first);
                    let stream = worker.guard.last_stream_owned();
                    while cursor < target_stop {
                        let boundary = worker
                            .first
                            .saturating_add(((cursor - worker.first) / 256 + 1).saturating_mul(256));
                        let finish = boundary.min(target_stop);
                        match worker
                            .guard
                            .completion_descriptor_owned(cursor, finish)
                            .and_then(|descriptor| {
                                worker.guard.submit_request_publication_completion_owned(
                                    &state,
                                    worker.activation.as_ref(),
                                    &descriptor,
                                    stream,
                                )
                            }) {
                            Ok(()) => {
                                {
                                    let mut resources = state.resources.lock();
                                    if let Some(target) = resources.workers.get_mut(worker_idx) {
                                        target.published_stop = target.published_stop.max(finish);
                                    }
                                }
                                if rank == Some(0) {
                                    let first_off = cursor - worker.first;
                                    let stop_off = finish - worker.first;
                                    if let Some(slice) = worker.slots.get(first_off..stop_off) {
                                        terminal_slots.extend_from_slice(slice);
                                    }
                                }
                            }
                            Err(error) => {
                                errors.push(error.into());
                                break;
                            }
                        }
                        cursor = finish;
                    }
                }
                if !terminal_slots.is_empty() && rank == Some(0) {
                    state
                        .resources
                        .lock()
                        .forward
                        .record_context_published_slots(&terminal_slots);
                }
            }
            Ok(_) => {}
            Err(error) => errors.push(error.into()),
        }
    }
    let mut joins = Vec::new();
    for worker in &workers {
        match worker.guard.close_request_publication_submissions_owned(
            &state, worker.activation.as_ref()) {
            Ok(join) => joins.push(join),
            Err(error) => errors.push(error.into()),
        }
    }
    for result in omni_native_runtime::task::collect_bounded(joins,
        std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await {
        match result {
            Ok(settled) => push_unique_publication_failures(
                &mut publication_errors,
                &mut publication_failures,
                settled,
            ),
            Err(error) => errors.push(error),
        }
    }
    let result = finish_workspace_request_inner_owned(
        registry,
        client.clone(),
        state.clone(),
        cancelled,
        publication_errors,
        publication_failures,
    )
    .await;
    let outcome = match result {
        Ok(value) => value,
        Err(error) => {
            errors.push(error);
            WorkspaceTerminalOutcome {
                cancelled: true,
                publication_errors: Vec::new(),
                publication_failures: Vec::new(),
            }
        }
    };
    Failure::combine("request submission closure or physical completion failed", errors, false)?;
    Ok(outcome)
}
