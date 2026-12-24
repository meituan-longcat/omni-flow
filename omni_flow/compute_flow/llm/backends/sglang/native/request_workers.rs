//! Projections of the original worker and activation owners for one request.
//! Accepted partial preparation stays on the same PreparedRequestState; neither
//! a Python result nor a notification is the resource lifetime authority.
use super::request_state::PreparedRequestState;
use crate::{
    forward::{Attach, PreparedForwardView},
    forward_handoff::{WorkerActivation, WorkerFactory, WorkerGuard},
    request_plan::WorkerBinding,
};
use omni_flow_data_flow_v2::types::DataFlowError;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::Arc;

pub(crate) type RequestWork = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<(), crate::sequence_cleanup::Failure>> + Send>,
>;

#[derive(Clone, Copy)]
pub(crate) struct ComputeContext {
    pub(crate) rank: u32,
    pub(crate) ordinal: u32,
    pub(crate) host: bool,
    pub(crate) device_kind: omni_flow_data_flow_v2::memory::DeviceKind,
    pub(crate) stream: u64,
    pub(crate) page_size: usize,
}

#[derive(Clone)]
pub(crate) struct RequestWorker {
    pub(crate) guard: WorkerGuard,
    pub(crate) plan_index: usize,
    pub(crate) placements: Option<Arc<crate::forward_handoff::PlacementReceipt>>,
    // Placement installs a whole immutable table. Forward snapshots share its
    // description; original guards and current engine-table checks remain the
    // resource and write authorities. Never deep-copy the full span per token.
    pub(crate) slots: Arc<[u32]>,
    // None means this request has not acquired a reusable held activation.
    // A newly created, partially prepared guard is still this request's ledger.
    pub(crate) activation: Option<WorkerActivation>,
    pub(crate) first: usize,
    pub(crate) rows: usize,
    pub(crate) publishable: bool,
    pub(crate) page_size: usize,
    pub(crate) published_stop: usize,
}

#[derive(Default)]
pub(crate) struct RequestResources {
    pub(crate) workers: Vec<RequestWorker>,
    pub(crate) activations: Vec<PreparedForwardView>,
    pub(crate) context: Option<ComputeContext>,
    pub(crate) token_slots: Option<Vec<u32>>,
    pub(crate) forward: crate::forward_handoff::request_batch::ForwardLedger,
}

impl ComputeContext {
    pub(crate) fn host_stub(page_size: usize) -> Self {
        Self {
            rank: 0,
            ordinal: 0,
            host: true,
            device_kind: omni_flow_data_flow_v2::memory::DeviceKind::Cuda,
            stream: 0,
            page_size,
        }
    }
    pub(crate) fn device_label(&self) -> String {
        if self.host {
            "cpu".to_owned()
        } else {
            format!("{}:{}", self.device_kind.as_str(), self.ordinal)
        }
    }
    pub(crate) fn new(binding: &WorkerBinding, device: &str, stream: u64) -> PyResult<Self> {
        Self::new_owned(binding, device, stream).map_err(crate::client::error)
    }
    pub(crate) fn new_owned(
        binding: &WorkerBinding,
        device: &str,
        stream: u64,
    ) -> omni_flow_data_flow_v2::types::Result<Self> {
        use omni_flow_data_flow_v2::memory::DeviceKind;
        let (ordinal, host, device_kind) = if device == "cpu" {
            if stream != 0 {
                return Err(DataFlowError::Invalid(
                    ("Host compute context requires stream zero").into(),
                ));
            }
            (0, true, DeviceKind::Cuda)
        } else {
            use omni_native_runtime::accelerator::{AcceleratorKind, ComputeDevice};
            match ComputeDevice::parse(device, None).map_err(DataFlowError::Invalid)? {
                ComputeDevice::Cpu => (0, true, DeviceKind::Cuda),
                ComputeDevice::Accelerator(AcceleratorKind::Cuda, ord) => (ord, false, DeviceKind::Cuda),
                ComputeDevice::Accelerator(AcceleratorKind::Npu, ord) => (ord, false, DeviceKind::Npu),
            }
        };
        Ok(Self {
            rank: binding.rank,
            ordinal,
            host,
            device_kind,
            stream,
            page_size: binding.page_size,
        })
    }
}

pub(crate) fn worker_work(
    state: Arc<PreparedRequestState>,
    factory: WorkerFactory,
    context: ComputeContext,
) -> Vec<RequestWork> {
    let work = (0..state.plan.writers.len()).map(|index| {
        let state = state.clone();
        let factory = factory.clone();
        Box::pin(async move {
            let plan = &state.plan.writers[index];
            let kv_lookahead = state
                .plan
                .metadata
                .get("kv_content_lookahead")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let retain_worker = state.plan.session_hold
                || (state.plan.publication_context.is_some()
                    && !(state.plan.publish_final_tail && kv_lookahead == 0));
            let held = if retain_worker {
                factory.held_owned(&plan.original_ticket, context.rank)?
            } else {
                None
            };
            let newly_created = held.is_none();
            let guard = match held {
                Some(guard) => guard,
                None => factory.create_with_capabilities_owned(
                    plan.original_authority.clone(),
                    plan.original_ticket.clone(),
                    plan.capabilities.clone(),
                    plan.local_pools.clone(),
                    context.rank,
                    context.ordinal,
                    context.host,
                    state
                        .plan
                        .metadata
                        .get("sequence_has_history")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false),
                    context.rank == plan.publication_delegate,
                )?,
            };
            // Fresh owners are retained before import IO. A reused held owner
            // is not ours to close until begin_activation succeeds.
            let mut mounted = if newly_created {
                let slot = state.retain_worker(RequestWorker {
                    guard: guard.clone(),
                    plan_index: index,
                    placements: None,
                    slots: Arc::from([]),
                    activation: None,
                    first: if plan.publishable { plan.first } else { 0 },
                    rows: plan.slots.len(),
                    publishable: plan.publishable,
                    page_size: context.page_size,
                    published_stop: if plan.publishable { plan.first } else { 0 },
                });
                guard.register_accepted_owned()?;
                guard.mount_request_owned(&state, None)?;
                Some(slot)
            } else {
                None
            };
            if newly_created {
                guard.prepare_native().await?;
            }
            if retain_worker {
                if newly_created {
                    guard.prepare_checkpoints_owned()?;
                    guard.retain_owned()?;
                }
                let start = if plan.publishable {
                    guard.bind_span_owned(plan.first, context.page_size, plan.slots.clone())?;
                    let first = plan
                        .first
                        .checked_mul(context.page_size)
                        .ok_or_else(|| DataFlowError::Invalid(("worker span overflow").into()))?;
                    let stop = plan
                        .first
                        .checked_add(plan.slots.len())
                        .and_then(|stop| stop.checked_mul(context.page_size))
                        .ok_or_else(|| DataFlowError::Invalid(("worker span overflow").into()))?;
                    first.max(state.plan.prefix_len.min(stop))
                } else {
                    guard.bind_resource_group_owned(
                        plan.resource_group
                            .as_ref()
                            .ok_or_else(|| {
                                DataFlowError::Invalid(("state writer lacks resource group").into())
                            })?
                            .group_id
                            .clone(),
                    )?;
                    state.plan.prefix_len
                };
                let activation = if state.plan.peer_session_hold || state.plan.cursor_rewind {
                    guard.begin_peer_synced_activation_owned(start)?
                } else {
                    guard.begin_activation_owned(start)?
                };
                // The exact accepted activation is now in this request's drain
                // ledger even if cancellation closes mount admission next.
                if let Some(slot) = mounted {
                    state.set_worker_activation_owned(slot, activation.clone())?;
                } else {
                    mounted = Some(state.retain_worker(RequestWorker {
                        guard: guard.clone(),
                        plan_index: index,
                        placements: None,
                        slots: Arc::from([]),
                        activation: Some(activation.clone()),
                        first: if plan.publishable { plan.first } else { 0 },
                        rows: plan.slots.len(),
                        publishable: plan.publishable,
                        page_size: context.page_size,
                        published_stop: if plan.publishable { plan.first } else { 0 },
                    }));
                }
                guard.mount_request_owned(&state, Some(&activation))?;
            }
            if let Some(completion) = &plan.completion {
                guard.bind_completion_templates_owned(
                    completion.first,
                    completion.original_wire.clone(),
                )?;
            }
            let (placements, slots, full_slots) = guard.placement_for_request_owned(
                plan,
                context.rank,
                &state.plan.slots,
                state.plan.session_hold,
            )?;
            state.set_worker_placement_owned(
                mounted.ok_or_else(|| {
                    DataFlowError::Invalid(
                        ("prepared worker has no original request ledger").into(),
                    )
                })?,
                placements,
                slots,
                full_slots,
            )?;
            guard.bind_stream_owned(context.stream)?;
            Ok::<_, crate::sequence_cleanup::Failure>(())
        }) as RequestWork
    });
    work.collect()
}

pub(crate) async fn prepare_activations(
    state: Arc<PreparedRequestState>,
    context: Attach,
    compute: ComputeContext,
) -> Vec<crate::sequence_cleanup::Failure> {
    let capabilities = match state
        .plan
        .activation_capabilities
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(capabilities) => capabilities,
        Err(error) => return vec![omni_flow_data_flow_v2::types::DataFlowError::from(error).into()],
    };
    let views = match crate::forward::prepare_capability_views_owned(
        context,
        capabilities,
        compute.rank,
        compute.host,
        compute.stream,
    )
    .await
    {
        Ok(views) => views,
        Err(error) => return vec![error],
    };
    let mut errors = Vec::new();
    for view in views {
        match view {
            Ok(view) => {
                // Keep the accepted batch before attempting an admission mount.
                // A failed mount cannot drop partially prepared physical IO.
                let batch = view.batch.clone();
                state.retain_activation(view);
                if let Err(error) = batch.attach_request_state_owned(&state) {
                    errors.push(error.into());
                }
                if let Err(error) = batch.bind_forward_owned(
                    if compute.host {
                        None
                    } else {
                        Some(compute.stream)
                    },
                    None,
                ) {
                    errors.push(error.into());
                }
            }
            Err(error) => errors.push(error),
        }
    }
    errors
}
