//! Role-side receiver for the durable, resource-group-scoped command mailbox.
//! No Python polling loop and no leader election. Stop joins the current Redis
//! operation before reporting completion; it never rolls back a drain fence.
use super::{resource_operations::{ManagedInstance, ResourceOperations, ResourceScope, ExecutionGroup}, resource_plan::ResourceVector,
    DiscoveryError, Result, ServiceRegistry};
use crate::roles::service::RoleAdmission;
use serde::{Deserialize, Serialize};
use std::{future::Future, sync::{Arc, Mutex}, time::Duration};
use tokio_util::sync::CancellationToken;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceControlBinding {
    pub scope: ResourceScope,
    pub resources: ResourceVector,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub execution: Option<ExecutionGroup>,
    #[serde(default, skip_serializing_if="std::collections::BTreeSet::is_empty")]
    pub exclusive_resources: std::collections::BTreeSet<String>,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct ReceiverStatus {
    pub operation_id: Option<String>,
    pub last_error: Option<String>,
    pub consecutive_errors: u32,
    pub quiet_period_remaining_ms: Option<u64>,
    /// Local admission owners only. This is not a session/MM/IO release receipt.
    pub admission_quiet: bool,
}

const MAX_TRANSIENT_REDIS_ERRORS: u32 = crate::hyperparams::discovery::RESOURCE_RECEIVER_MAX_TRANSIENT_ERRORS;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdmissionDrainReceipt {
    pub operation_id: String,
    pub instance: ManagedInstance,
}

pub struct ResourceReceiver {
    journal: ResourceOperations,
    local: ManagedInstance,
    stop: CancellationToken,
    done: CancellationToken,
    status: Arc<Mutex<ReceiverStatus>>,
    changed: Arc<omni_native_runtime::io::Notify>,
    admission: RoleAdmission,
}
impl ResourceReceiver {
    /// Startup-only binding, supplied by the deployment owner. Missing bindings
    /// disable conversion; they must never default to a different resource group.
    pub fn start(registry: ServiceRegistry, admission: RoleAdmission, binding: ResourceControlBinding) -> Result<Self> {
        let meta = registry.current_role_meta()?;
        if meta.boot_id.is_empty() || binding.resources.quantities.is_empty()
            || binding.resources.quantities.iter().any(|(key, amount)| key.is_empty() || *amount == 0) {
            return Err(DiscoveryError::Invalid("resource receiver requires boot identity and positive resources".into()));
        }
        if binding.execution.as_ref().is_some_and(|group| group.id.is_empty() || i64::from(group.members) != meta.node_world_size)
            || (meta.node_world_size > 1 && binding.execution.is_none())
            || binding.exclusive_resources.iter().any(|key| binding.resources.quantities.get(key) != Some(&1)) {
            return Err(DiscoveryError::Invalid("invalid execution group or physical resource binding".into()));
        }
        let journal = registry.resource_operations(binding.scope.clone())?;
        let local = ManagedInstance {scope: binding.scope, resources: binding.resources,
            execution: binding.execution, exclusive_resources: binding.exclusive_resources,
            identity: super::resource_plan::InstanceVersion {instance_id: meta.instance_id, boot_id: meta.boot_id}, role: meta.name};
        let receiver = Self {journal: journal.clone(), local: local.clone(), stop: CancellationToken::new(), done: CancellationToken::new(), status: Arc::new(Mutex::new(Default::default())),
            changed: Arc::new(omni_native_runtime::io::Notify::new()), admission: admission.clone()};
        let stop = receiver.stop.clone(); let done = receiver.done.clone(); let status = receiver.status.clone(); let changed = receiver.changed.clone();
        omni_native_runtime::task::Task::spawn_background(async move {
            let outcome = omni_native_runtime::task::catch_unwind(run(journal, local, registry, admission, stop, status.clone(), changed)).await;
            if outcome.is_err() { status.lock().unwrap_or_else(|error| error.into_inner()).last_error = Some("resource receiver panicked".into()); }
            done.cancel();
        });
        Ok(receiver)
    }
    /// Check the original active operation and exact startup resource binding.
    /// Inventory is read-only, but still cannot cross group/boot or select an
    /// instance that the operation retains. Recheck after every native IO.
    pub async fn conversion_operation(&self,operation_id:&str)->Result<super::resource_operations::ResourceOperation> {
        if self.stop.is_cancelled() || self.done.is_cancelled() || self.status().last_error.is_some() {
            return Err(DiscoveryError::Invalid("resource receiver stopped or failed".into()));
        }
        let operation=self.journal.active().await?.ok_or_else(||DiscoveryError::Invalid("no active conversion".into()))?;
        let member=operation.inventory.instances.get(&self.local.identity.instance_id);
        if operation.operation_id!=operation_id || member.is_none_or(|member|
            member.identity!=self.local.identity || member.scope!=self.local.scope || member.role!=self.local.role
            || member.resources!=self.local.resources || member.execution!=self.local.execution
            || member.exclusive_resources!=self.local.exclusive_resources) {
            return Err(DiscoveryError::Invalid("conversion incarnation differs from original inventory".into()));
        }
        Ok(operation)
    }
    pub async fn authorize_idle_inventory(&self, operation_id:&str)->Result<AdmissionDrainReceipt> {
        let operation=self.conversion_operation(operation_id).await?;
        if !operation.plan.remove.iter().any(|item|item.instance==self.local.identity) {
            return Err(DiscoveryError::Invalid("idle inventory is outside the selected conversion incarnation".into()));
        }
        self.wait_admission_quiet(operation_id,CancellationToken::new()).await
    }
    /// Publishers in another group may acknowledge subscription changes, but
    /// cannot acquire conversion authority over that group's roles/resources.
    pub async fn verify_inventory_member(&self)->Result<()> {
        if self.stop.is_cancelled() || self.done.is_cancelled() || self.status().last_error.is_some() {
            return Err(DiscoveryError::Invalid("publisher receiver stopped or failed".into()));
        }
        let inventory=self.journal.inventory().await?.ok_or_else(||DiscoveryError::Invalid("publisher inventory unavailable".into()))?;
        let actual=inventory.instances.get(&self.local.identity.instance_id);
        if actual.is_none_or(|member|member.identity!=self.local.identity || member.scope!=self.local.scope
            || member.role!=self.local.role || member.resources!=self.local.resources || member.execution!=self.local.execution
            || member.exclusive_resources!=self.local.exclusive_resources) {
            return Err(DiscoveryError::Invalid("publisher differs from current original inventory".into()));
        }
        Ok(())
    }
    pub(crate) fn retirement_journal(&self)->ResourceOperations {self.journal.clone()}
    pub(crate) fn retirement_stopped(&self)->bool {
        self.stop.is_cancelled() && self.done.is_cancelled() && self.admission.status()=="stopped"
    }
    pub fn descriptor(&self) -> ManagedInstance { self.local.clone() }
    pub fn status(&self) -> ReceiverStatus { self.status.lock().unwrap().clone() }
    /// Read-only native wait. Cancellation stops this observer, never reopens
    /// admission, rolls back the durable command or cancels a live request.
    pub async fn wait_admission_quiet(&self, operation_id: &str, cancel: CancellationToken) -> Result<AdmissionDrainReceipt> {
        if operation_id.is_empty() || operation_id.len() > 256 {
            return Err(DiscoveryError::Invalid("invalid conversion operation ID".into()));
        }
        loop {
            // Arm before reading state so a poll completion cannot be lost.
            let changed = self.changed.notified();
            let mut changed = std::pin::pin!(changed); changed.as_mut().enable();
            if cancel.is_cancelled() { return Err(DiscoveryError::Invalid("admission wait cancelled".into())); }
            if self.stop.is_cancelled() || self.done.is_cancelled() {
                return Err(DiscoveryError::Invalid("resource receiver stopped before admission receipt".into()));
            }
            let status = self.status();
            if let Some(error) = status.last_error {
                if status.consecutive_errors >= MAX_TRANSIENT_REDIS_ERRORS {
                    return Err(DiscoveryError::Invalid(format!("resource receiver failed: {error}")));
                }
            }
            if let Some(current) = status.operation_id {
                if current != operation_id {
                    return Err(DiscoveryError::Invalid("admission wait belongs to another conversion".into()));
                }
                if status.quiet_period_remaining_ms == Some(0) && status.admission_quiet && self.admission.draining_is_idle() {
                    return Ok(AdmissionDrainReceipt {operation_id: current, instance: self.local.clone()});
                }
            }
            let mut stopped = std::pin::pin!(self.stop.cancelled());
            let mut done = std::pin::pin!(self.done.cancelled());
            let mut cancelled = std::pin::pin!(cancel.cancelled());
            std::future::poll_fn(|cx| {
                if stopped.as_mut().poll(cx).is_ready() || done.as_mut().poll(cx).is_ready()
                    || cancelled.as_mut().poll(cx).is_ready() { return std::task::Poll::Ready(()); }
                changed.as_mut().poll(cx).map(|_| ())
            }).await;
        }
    }
    pub async fn close(&self) {
        self.stop.cancel();
        self.done.cancelled().await;
    }
}
impl Drop for ResourceReceiver {
    fn drop(&mut self) { self.stop.cancel(); }
}
async fn run(journal: ResourceOperations, local: ManagedInstance, registry: ServiceRegistry,
    admission: RoleAdmission, stop: CancellationToken, status: Arc<Mutex<ReceiverStatus>>,
    changed: Arc<omni_native_runtime::io::Notify>) {
    let mut quiet: Option<(String, std::time::Instant, u64)> = None;
    let mut active_drain_op: Option<String> = None;
    while !stop.is_cancelled() {
        // Do not cancel/drop in-flight Redis IO when stop is requested.
        match journal.receive_drain(&local, &registry, &admission).await {
            Ok(command) => {
                if let Some(command) = command {
                    let mut status = status.lock().unwrap();
                    status.last_error = None;
                    status.consecutive_errors = 0;
                    // Start after the local fence and published ACK; this is
                    // conservative if publishing was delayed. Never restore a
                    // different boot's monotonic timestamp from Redis.
                    if quiet.as_ref().is_none_or(|(id, _, _)| id != &command.operation_id) {
                        match command.policy.quiet_period_ms() {
                            Ok(duration) => quiet = Some((command.operation_id.clone(), std::time::Instant::now(), duration)),
                            Err(error) => {
                                status.last_error = Some(error.to_string());
                                status.consecutive_errors = MAX_TRANSIENT_REDIS_ERRORS;
                                status.admission_quiet = false;
                                return;
                            },
                        }
                    }
                    let (_, started, duration) = quiet.as_ref().unwrap();
                    let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                    let remaining = duration.saturating_sub(elapsed);
                    active_drain_op = Some(command.operation_id.clone());
                    status.operation_id = Some(command.operation_id);
                    status.quiet_period_remaining_ms = Some(remaining);
                    status.admission_quiet = remaining == 0 && admission.draining_is_idle();
                } else {
                    if let Some(prev_op) = active_drain_op.take() {
                        if journal.is_pre_teardown_failure(&prev_op, &local).await.unwrap_or(false) {
                            if admission.abort_draining().unwrap_or(false) {
                                let _ = registry.publish_healthy_async(&local.identity).await;
                            }
                        }
                    }
                    let mut status = status.lock().unwrap();
                    status.last_error = None;
                    status.consecutive_errors = 0;
                    quiet = None;
                    status.operation_id = None;
                    status.quiet_period_remaining_ms = None;
                    status.admission_quiet = false;
                }
            },
            Err(error) => {
                let mut status = status.lock().unwrap();
                let fatal = matches!(&error, DiscoveryError::Invalid(_));
                status.last_error = Some(error.to_string());
                status.consecutive_errors = if fatal {
                    MAX_TRANSIENT_REDIS_ERRORS
                } else {
                    status.consecutive_errors.saturating_add(1)
                };
                status.admission_quiet = false;
            },
        }
        changed.notify_waiters();
        let poll_ms = crate::hyperparams::discovery::RESOURCE_RECEIVER_POLL_INTERVAL_MS;
        let sleep_ms = match &quiet {
            Some((_, started, duration)) => {
                let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                let remaining = duration.saturating_sub(elapsed);
                if remaining == 0 { poll_ms } else { remaining.clamp(50, poll_ms) }
            }
            None => poll_ms,
        };
        let mut timer = Box::pin(omni_native_runtime::io::sleep(Duration::from_millis(sleep_ms)));
        let mut cancelled = Box::pin(stop.cancelled());
        std::future::poll_fn(|cx| {
            if cancelled.as_mut().poll(cx).is_ready() { return std::task::Poll::Ready(()); }
            timer.as_mut().poll(cx).map(|_| ())
        }).await;
    }
}

/// Factual placement returned by the launcher/Ray. Conversion accounting and
/// identities are derived here, so Python has no independent resource policy.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RolePlacement {
    pub scope: ResourceScope,
    pub execution_id: String,
    pub node_id: String,
    pub node_rank: u32,
    pub node_count: u32,
    pub cpu_per_node: f64,
    pub accelerator_kind: String,
    pub accelerator_ids: Vec<u32>,
}
impl ResourceControlBinding {
    pub fn from_placement(placement: RolePlacement) -> Result<Self> {
        placement.scope.validate()?;
        if placement.execution_id.is_empty() || placement.node_id.is_empty() || placement.node_count == 0
            || placement.node_rank >= placement.node_count || !placement.cpu_per_node.is_finite() || placement.cpu_per_node < 0.0
            || placement.accelerator_kind.is_empty() {
            return Err(DiscoveryError::Invalid("invalid launcher resource placement".into()));
        }
        // Match the actual PG planner: role.resource.cpu is reserved on each
        // participating bundle, not divided among ranks. Exclude the bundle's
        // extra control-plane reservation from role-owned releasable capacity.
        let scaled = placement.cpu_per_node * 1_000_000.0;
        if scaled >= u64::MAX as f64 || (scaled - scaled.round()).abs() > 0.000001 {
            return Err(DiscoveryError::Invalid("CPU resource precision exceeds one millionth of a core".into()));
        }
        let cpu = scaled.round() as u64;
        let mut quantities = std::collections::BTreeMap::new();
        if cpu > 0 {
            quantities.insert(serde_json::to_string(&(&placement.node_id, "cpu_microcores")).unwrap(), cpu);
        }
        let mut exclusive_resources = std::collections::BTreeSet::new();
        for device in placement.accelerator_ids {
            let key = serde_json::to_string(&(&placement.node_id, "accelerator", &placement.accelerator_kind, device)).unwrap();
            if quantities.insert(key.clone(), 1).is_some() {
                return Err(DiscoveryError::Invalid("duplicate physical accelerator in placement".into()));
            }
            exclusive_resources.insert(key);
        }
        if quantities.is_empty() { return Err(DiscoveryError::Invalid("role placement has no resources".into())); }
        Ok(Self {scope: placement.scope, resources: ResourceVector {quantities}, exclusive_resources,
            execution: Some(ExecutionGroup {id: placement.execution_id, members: placement.node_count})})
    }
}


#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceMemberRegistration {
    pub role: String,
    pub binding: ResourceControlBinding,
    pub reported: ManagedInstance,
}
impl ResourceMemberRegistration {
    pub fn verify(self) -> Result<ManagedInstance> {
        let member = &self.reported;
        if member.scope != self.binding.scope || member.resources != self.binding.resources
            || member.execution != self.binding.execution || member.exclusive_resources != self.binding.exclusive_resources
            || member.role != self.role {
            return Err(DiscoveryError::Invalid("actor descriptor disagrees with launcher placement".into()));
        }
        Ok(self.reported)
    }
}

#[cfg(test)]
mod placement_tests {
    use super::*;
    fn placement(rank: u32) -> RolePlacement {
        RolePlacement {scope: ResourceScope {deployment_id: "deploy".into(), resource_group: "group".into()},
            execution_id: "replica".into(), node_id: format!("node-{rank}"), node_rank: rank, node_count: 3,
            cpu_per_node: 1.0, accelerator_kind: "GPU".into(), accelerator_ids: vec![2, 5]}
    }
    #[test]
    fn placement_preserves_physical_devices_and_exact_cpu_total() {
        let mut total = 0;
        for rank in 0..3 {
            let binding = ResourceControlBinding::from_placement(placement(rank)).unwrap();
            assert_eq!(binding.exclusive_resources.len(), 2);
            total += binding.resources.quantities.iter().filter(|(key, _)| !binding.exclusive_resources.contains(*key))
                .map(|(_, value)| *value).sum::<u64>();
            assert_eq!(binding.execution.unwrap().members, 3);
        }
        assert_eq!(total, 3_000_000);
    }
    #[test]
    fn invalid_placement_is_not_silently_normalized() {
        let mut value = placement(0); value.accelerator_ids = vec![2, 2];
        assert!(ResourceControlBinding::from_placement(value).is_err());
        let mut value = placement(0); value.cpu_per_node = f64::NAN;
        assert!(ResourceControlBinding::from_placement(value).is_err());
        let mut value = placement(0); value.cpu_per_node = 0.0000001;
        assert!(ResourceControlBinding::from_placement(value).is_err());
        let mut value = placement(3);
        assert!(ResourceControlBinding::from_placement(value.clone()).is_err());
        value.node_rank = 0; value.scope.resource_group.clear();
        assert!(ResourceControlBinding::from_placement(value).is_err());
    }
}
