//! Authoritative resource-group inventory and physical placement checks.
use super::{resource_plan::{InstanceVersion, ResourcePlan, ResourceVector}, DiscoveryError, Result};
use super::{redis_pool::RedisPool, resource_plan::DrainEvidence};
use std::sync::Arc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
mod templates;
pub use templates::PlacementTemplate;

fn invalid(message: impl Into<String>) -> DiscoveryError { DiscoveryError::Invalid(message.into()) }
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceScope {
    pub deployment_id: String,
    pub resource_group: String,
}
impl ResourceScope {
    pub(crate) fn validate(&self) -> Result<()> {
        for value in [&self.deployment_id, &self.resource_group] {
            if value.is_empty() || value.len() > 256 { return Err(invalid("invalid resource scope")); }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionGroup {
    pub id: String,
    pub members: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManagedInstance {
    pub scope: ResourceScope,
    pub identity: InstanceVersion,
    pub role: String,
    pub resources: ResourceVector,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub execution: Option<ExecutionGroup>,
    /// Exact physical resource identities. Multiple users do not multiply
    /// capacity; the last selected user must release before reuse is possible.
    #[serde(default, skip_serializing_if="BTreeSet::is_empty")]
    pub exclusive_resources: BTreeSet<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeploymentInventory {
    pub scope: ResourceScope,
    pub version: u64,
    pub instances: BTreeMap<String, ManagedInstance>,
    /// Trusted resource shape; plans separately name the exact released devices.
    pub templates: BTreeMap<String, PlacementTemplate>,
}
impl DeploymentInventory {
    pub fn validate(&self) -> Result<()> {
        self.scope.validate()?;
        for (id, instance) in &self.instances {
            if instance.scope != self.scope || id.is_empty() || id != &instance.identity.instance_id || instance.identity.boot_id.is_empty()
                || instance.role.is_empty() {
                return Err(invalid("invalid managed instance identity"));
            }
            valid_resources(&instance.resources)?;
        }
        let mut groups: BTreeMap<&str, (u32, usize)> = BTreeMap::new();
        let mut exclusive = BTreeSet::new();
        for instance in self.instances.values() {
            for key in &instance.exclusive_resources {
                if instance.resources.quantities.get(key) != Some(&1) {
                    return Err(invalid("exclusive resource must name exactly one physical unit"));
                }
                exclusive.insert(key);
            }
            if let Some(group) = &instance.execution {
                if group.id.is_empty() || group.members == 0 { return Err(invalid("invalid execution group")); }
                let entry = groups.entry(&group.id).or_insert((group.members, 0));
                if entry.0 != group.members {
                    return Err(invalid("execution group has inconsistent member count"));
                }
                entry.1 += 1;
            }
        }
        if groups.values().any(|(expected, count)| *count != *expected as usize) {
            return Err(invalid("incomplete execution group inventory"));
        }
        for instance in self.instances.values() {
            if instance.resources.quantities.keys().any(|key| exclusive.contains(key) && !instance.exclusive_resources.contains(key)) {
                return Err(invalid("physical resource cannot also be counted as additive capacity"));
            }
        }
        for (role, resources) in &self.templates {
            if role.is_empty() { return Err(invalid("empty role template")); }
            resources.validate()?;
        }
        Ok(())
    }
    pub fn validate_plan(&self, plan: &ResourcePlan) -> Result<()> {
        self.validate()?;
        plan.validate(self.version)?;
        for candidate in &plan.remove {
            let current = self.instances.get(&candidate.instance.instance_id)
                .ok_or_else(|| invalid("release instance is not managed by this deployment"))?;
            if current.identity != candidate.instance || current.resources != candidate.resources {
                return Err(invalid("release identity/resources disagree with deployment inventory"));
            }
        }
        let selected: BTreeSet<_> = plan.remove.iter().map(|item| &item.instance.instance_id).collect();
        for id in &selected {
            if let Some(group) = &self.instances[*id].execution {
                if self.instances.iter().any(|(other, member)| member.execution.as_ref().is_some_and(|value| value.id == group.id)
                    && !selected.contains(other)) {
                    return Err(invalid("conversion must select the entire execution group"));
                }
            }
        }
        let mut released = ResourceVector::default();
        for id in &selected {
            let instance = &self.instances[*id];
            for (key, amount) in &instance.resources.quantities {
                if instance.exclusive_resources.contains(key) {
                    if self.instances.iter().any(|(other, member)| other != *id && member.resources.quantities.contains_key(key)) {
                        return Err(invalid("conversion requires exclusive physical devices"));
                    }
                    released.quantities.insert(key.clone(), *amount);
                } else {
                    let total = released.quantities.entry(key.clone()).or_default();
                    *total = total.checked_add(*amount).ok_or_else(|| invalid("release total overflow"))?;
                }
            }
        }
        let mut demand = ResourceVector::default();
        for target in &plan.add {
            for (key, amount) in &target.resources.quantities {
                let total = demand.quantities.entry(key.clone()).or_default();
                *total = total.checked_add(*amount).ok_or_else(|| invalid("demand total overflow"))?;
            }
        }
        if !released.covers(&demand) {
            return Err(invalid("resources are still shared by retained instances or insufficient"));
        }
        for target in &plan.add {
            if !self.templates.get(&target.role).is_some_and(|shape| shape.matches(&target.resources)) {
                return Err(invalid("target resources disagree with deployment template"));
            }
        }
        Ok(())
    }
}
fn valid_resources(resources: &ResourceVector) -> Result<()> {
    if resources.quantities.is_empty() || resources.quantities.iter().any(|(key, amount)|key.is_empty() || *amount == 0) {
        return Err(invalid("managed resource quantities must be known and positive"));
    }
    Ok(())
}

fn encode<T: Serialize>(value: &T) -> Result<String> {
    serde_json::to_string(value).map_err(|error| invalid(error.to_string()))
}
fn decode<T: serde::de::DeserializeOwned>(value: &str) -> Result<T> {
    serde_json::from_str(value).map_err(|error| invalid(error.to_string()))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceOperation {
    pub operation_id: String,
    pub plan: ResourcePlan,
    /// The immutable authoritative inventory used for admission and recovery.
    pub inventory: DeploymentInventory,
}

/// Durable per-incarnation notification derived from the accepted operation.
/// Receivers poll the journal; delivery is at-least-once and the acknowledgement
/// is written only after the local admission and discovery fences are applied.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrainCommand {
    pub scope: ResourceScope,
    pub operation_id: String,
    pub target: InstanceVersion,
    pub role: String,
    pub policy: super::resource_plan::DrainPolicy,
}
/// Produced by the native lifecycle/launcher boundary after joining real
/// physical fences. Not an HTTP request schema and never accepted from a UI.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleasedInstance {
    pub scope: ResourceScope,
    pub identity: InstanceVersion,
    pub evidence: DrainEvidence,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceCompletion {
    pub released: BTreeMap<String, ReleasedInstance>,
    pub launched: Vec<ManagedInstance>,
}
impl ResourceOperation {
    pub(crate) fn completed_inventory(&self, completion: &ResourceCompletion) -> Result<DeploymentInventory> {
        self.inventory.validate_plan(&self.plan)?;
        if completion.released.len() != self.plan.remove.len() || completion.launched.len() != self.plan.add.len() {
            return Err(invalid("completion does not cover the full resource operation"));
        }
        let mut next = self.inventory.clone();
        for candidate in &self.plan.remove {
            let receipt = completion.released.get(&candidate.instance.instance_id)
                .ok_or_else(|| invalid("missing physical release receipt"))?;
            if receipt.scope != self.inventory.scope || receipt.identity != candidate.instance || !receipt.evidence.reusable() {
                return Err(invalid("release receipt has wrong incarnation or incomplete fences"));
            }
            next.instances.remove(&candidate.instance.instance_id);
        }
        let mut demand = self.plan.add.clone();
        for instance in &completion.launched {
            if self.inventory.instances.values().any(|old| old.identity == instance.identity) {
                return Err(invalid("launch reused a prior incarnation"));
            }
            let position = demand.iter().position(|target| target.role == instance.role && target.resources == instance.resources)
                .ok_or_else(|| invalid("launched instance does not satisfy planned demand"))?;
            demand.remove(position);
            self.inventory.templates[&instance.role].validate_member(instance)?;
            if next.instances.insert(instance.identity.instance_id.clone(), instance.clone()).is_some() {
                return Err(invalid("launch overwrote another managed instance"));
            }
        }
        next.version = next.version.checked_add(1).ok_or_else(|| invalid("inventory revision overflow"))?;
        next.validate()?;
        Ok(next)
    }
}

#[derive(Clone)]
pub struct ResourceOperations { pool: Arc<RedisPool>, key: String, scope: ResourceScope }
impl ResourceOperations {
    pub fn scope(&self) -> &ResourceScope { &self.scope }
    pub fn connect(redis_connection: &str, scope: ResourceScope) -> Result<Self> {
        Self::new(RedisPool::new(redis_connection, 4)?, scope)
    }
    pub fn connect_for_version(
        redis_connection: &str,
        scope: ResourceScope,
        service_version: Option<u64>,
    ) -> Result<Self> {
        let key_space = super::version::KeySpace::for_version(service_version)?;
        Self::new_in(RedisPool::new(redis_connection, 4)?, key_space, scope)
    }
    /// Full launcher roster, after all actors have reported their real boot.
    /// Runtime changes must use operation completion, not this startup path.
    pub async fn register_members(&self, members: Vec<ManagedInstance>) -> Result<DeploymentInventory> {
        self.register_members_with_templates(members, BTreeMap::new()).await
    }
    pub async fn register_members_with_templates(
        &self,
        members: Vec<ManagedInstance>,
        extra_templates: BTreeMap<String, PlacementTemplate>,
    ) -> Result<DeploymentInventory> {
        let mut instances = BTreeMap::new();
        for member in members {
            if instances.insert(member.identity.instance_id.clone(), member).is_some() {
                return Err(invalid("duplicate launcher member"));
            }
        }
        let mut templates = templates::registered_templates(&instances);
        for (role, tpl) in extra_templates {
            tpl.validate()?;
            templates.entry(role).or_insert(tpl);
        }
        let next = DeploymentInventory {scope: self.scope.clone(),
            version: 0,
            templates, instances};
        if let Err(error) = self.install_inventory(None, &next).await {
            // Only an exact startup replay can observe success. A restarted
            // launcher cannot overwrite a live or newer inventory.
            let existing = self.inventory().await?;
            if existing.as_ref().map(encode).transpose()? != Some(encode(&next)?) {
                return Err(error);
            }
        }
        Ok(next)
    }
    /// Authoritative launcher reconciliation after fault recovery (GroupRestartMonitor,
    /// ClusterReconciler, or post-failure physical reconciliation). Atomically updates
    /// the live inventory, preserves registered role templates, and clears any
    /// `restart_pending` reservation once no active conversion is in flight.
    pub async fn reconcile_inventory(
        &self,
        members: Vec<ManagedInstance>,
        extra_templates: BTreeMap<String, PlacementTemplate>,
    ) -> Result<DeploymentInventory> {
        let mut instances = BTreeMap::new();
        for member in members {
            if instances.insert(member.identity.instance_id.clone(), member).is_some() {
                return Err(invalid("duplicate launcher member"));
            }
        }
        let existing = self.inventory().await?;
        let mut templates = existing
            .as_ref()
            .map(|inv| inv.templates.clone())
            .unwrap_or_default();
        for (role, tpl) in templates::registered_templates(&instances) {
            templates.insert(role, tpl);
        }
        for (role, tpl) in extra_templates {
            tpl.validate()?;
            templates.entry(role).or_insert(tpl);
        }
        let next_version = existing
            .as_ref()
            .map(|inv| inv.version.checked_add(1).ok_or_else(|| invalid("inventory revision overflow")))
            .transpose()?
            .unwrap_or(0);
        let next = DeploymentInventory {
            scope: self.scope.clone(),
            version: next_version,
            templates,
            instances,
        };
        next.validate()?;
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(r#"
if redis.call('HEXISTS',KEYS[1],'active')==1 then return 'active' end
local old=redis.call('HGET',KEYS[1],'inventory')
if (old or '')~=ARGV[1] then return 'stale' end
redis.call('HSET',KEYS[1],'inventory',ARGV[2])
redis.call('HDEL',KEYS[1],'restart_pending')
return 'ok'
"#));
        let result: String = self.pool.invoke_script(
            script,
            vec![self.key.clone()],
            vec![existing.as_ref().map(encode).transpose()?.unwrap_or_default(), encode(&next)?],
        ).await?;
        if result != "ok" { return Err(invalid(format!("inventory reconciliation rejected: {result}"))); }
        Ok(next)
    }
    pub(super) fn new(pool: Arc<RedisPool>, scope: ResourceScope) -> Result<Self> {
        Self::new_in(pool, super::version::KeySpace::default(), scope)
    }
    pub(super) fn new_in(
        pool: Arc<RedisPool>,
        key_space: super::version::KeySpace,
        scope: ResourceScope,
    ) -> Result<Self> {
        scope.validate()?;
        // JSON encoding prevents collisions between deployment/group names.
        Ok(Self {pool, key: key_space.resource_operations(&encode(&scope)?), scope})
    }
    /// Deployment registration/update, never exposed as a WebUI mutation. The
    /// exact prior value and absence of a reserved operation are both checked.
    pub async fn install_inventory(&self, expected: Option<&DeploymentInventory>, next: &DeploymentInventory) -> Result<()> {
        next.validate()?;
        if next.scope != self.scope || expected.is_some_and(|old| old.scope != self.scope) {
            return Err(invalid("cross-resource-group inventory update forbidden"));
        }
        match expected {
            None if next.version != 0 => return Err(invalid("initial inventory version must be zero")),
            Some(old) if old.version.checked_add(1) != Some(next.version) => return Err(invalid("inventory revision must advance once")),
            _ => {},
        }
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(r#"
local old=redis.call('HGET',KEYS[1],'inventory')
if redis.call('HEXISTS',KEYS[1],'active')==1 or redis.call('HEXISTS',KEYS[1],'restart_pending')==1 then return 'reserved' end
if (old or '')~=ARGV[1] then return 'stale' end
redis.call('HSET',KEYS[1],'inventory',ARGV[2])
return 'ok'
"#));
        let result: String = self.pool.invoke_script(
            script,
            vec![self.key.clone()],
            vec![expected.map(encode).transpose()?.unwrap_or_default(), encode(next)?],
        ).await?;
        if result != "ok" { return Err(invalid(format!("inventory update rejected: {result}"))); }
        Ok(())
    }
    pub async fn inventory(&self) -> Result<Option<DeploymentInventory>> {
        let raw: Option<String> = self.pool.query_command(redis::cmd("HGET").arg(&self.key).arg("inventory").clone()).await?;
        raw.as_deref().map(decode).transpose()
    }
    pub async fn get(&self, operation_id: &str) -> Result<Option<ResourceOperation>> {
        validate_id(operation_id)?;
        let raw: Option<String> = self.pool.query_command(redis::cmd("HGET").arg(&self.key).arg(format!("operation/{operation_id}")).clone()).await?;
        raw.as_deref().map(decode).transpose()
    }
    pub async fn active(&self) -> Result<Option<ResourceOperation>> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(r#"
local id=redis.call('HGET',KEYS[1],'active')
if not id then return false end
return redis.call('HGET',KEYS[1],'operation/'..id)
"#));
        let raw: Option<String> = self.pool.invoke_script(script, vec![self.key.clone()], Vec::new()).await?;
        raw.as_deref().map(decode).transpose()
    }
    /// This is the shared notification path for every role, independent of
    /// backend/model. `local` is bound by the deployment owner at startup.
    pub async fn pending_drain(&self, local: &ManagedInstance) -> Result<Option<DrainCommand>> {
        if local.scope != self.scope { return Err(invalid("cross-resource-group notification forbidden")); }
        let Some(operation) = self.active().await? else { return Ok(None); };
        if operation.inventory.scope != self.scope { return Err(invalid("notification scope mismatch")); }
        if !operation.plan.remove.iter().any(|item| item.instance.instance_id == local.identity.instance_id) {
            return Ok(None);
        }
        let expected = operation.inventory.instances.get(&local.identity.instance_id)
            .ok_or_else(|| invalid("notification target missing from inventory"))?;
        if encode(expected)? != encode(local)? { return Err(invalid("notification target incarnation/role/resources changed")); }
        operation.plan.drain_policy.quiet_period_ms()?;
        Ok(Some(DrainCommand {scope: self.scope.clone(), operation_id: operation.operation_id,
            target: local.identity.clone(), role: local.role.clone(), policy: operation.plan.drain_policy}))
    }
    /// Called by a native role lifecycle receiver. No client-supplied ack can
    /// impersonate local execution: both native owners must match the target.
    pub async fn receive_drain(&self, local: &ManagedInstance,
        registry: &super::ServiceRegistry, admission: &crate::roles::service::RoleAdmission) -> Result<Option<DrainCommand>> {
        let Some(command) = self.pending_drain(local).await? else { return Ok(None); };
        let current = registry.current_role_meta()?;
        if current.instance_id != local.identity.instance_id || current.boot_id != local.identity.boot_id || current.name != local.role {
            return Err(invalid("notification was delivered to another role incarnation"));
        }
        admission.begin_draining().map_err(|error| invalid(error.to_string()))?;
        registry.publish_draining_async(&local.identity).await?;
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(r#"
if redis.call('HGET',KEYS[1],'active')~=ARGV[1] then return 'not_active' end
local field='drain_ack/'..ARGV[2]
local old=redis.call('HGET',KEYS[1],field)
if old and old~=ARGV[3] then return 'conflict' end
redis.call('HSET',KEYS[1],field,ARGV[3])
return 'ok'
"#));
        let result: String = self.pool.invoke_script(
            script,
            vec![self.key.clone()],
            vec![
                command.operation_id.clone(),
                encode(&(&command.operation_id, &command.target))?,
                encode(&command)?,
            ],
        ).await?;
        if result != "ok" { return Err(invalid(format!("drain acknowledgement rejected: {result}"))); }
        Ok(Some(command))
    }
    pub async fn drain_acknowledged(&self, command: &DrainCommand) -> Result<bool> {
        if command.scope != self.scope { return Err(invalid("cross-resource-group acknowledgement forbidden")); }
        let raw: Option<String> = self.pool.query_command(redis::cmd("HGET").arg(&self.key)
            .arg(format!("drain_ack/{}", encode(&(&command.operation_id, &command.target))?)).clone()).await?;
        Ok(raw == Some(encode(command)?))
    }
    /// Atomic inventory commit only after the launcher has validated readiness
    /// and collected every release fence. Partial failure leaves the reservation
    /// intact; timeouts or Entry disconnection cannot free it.
    pub async fn complete(&self, operation_id: &str, completion: &ResourceCompletion) -> Result<DeploymentInventory> {
        let operation = self.get(operation_id).await?.ok_or_else(|| invalid("resource operation missing"))?;
        if operation.inventory.scope != self.scope { return Err(invalid("resource operation scope mismatch")); }
        let next = operation.completed_inventory(completion)?;
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(r#"
local done=redis.call('HGET',KEYS[1],'completion/'..ARGV[1])
if done then
    if done==ARGV[4] then return {'ok'} end
    return {'conflict'}
end
if redis.call('HGET',KEYS[1],'active')~=ARGV[1] then return {'not_active'} end
if redis.call('HGET',KEYS[1],'operation/'..ARGV[1])~=ARGV[2] then return {'conflict'} end
if redis.call('HGET',KEYS[1],'inventory')~=ARGV[3] then return {'stale'} end
local index=redis.call('HGET',KEYS[1],'idle-index/'..ARGV[1])
if index then
    for _,field in pairs(cjson.decode(index)) do
        local row=redis.call('HGET',KEYS[1],field)
        if not row or cjson.decode(row).phase~='complete' then return {'idle_reconciliation_required'} end
    end
end
redis.call('HSET',KEYS[1],'completion/'..ARGV[1],ARGV[4],'inventory',ARGV[5])
redis.call('HDEL',KEYS[1],'active','last_failure','phase/'..ARGV[1],'control/'..ARGV[1])
return {'ok'}
"#));
        let result: Vec<String> = self.pool.invoke_script(
            script,
            vec![self.key.clone()],
            vec![
                operation_id.to_owned(),
                encode(&operation)?,
                encode(&operation.inventory)?,
                encode(completion)?,
                encode(&next)?,
            ],
        ).await?;
        if result.first().map(String::as_str) != Some("ok") {
            return Err(invalid(format!("resource completion rejected: {}", result.first().map(String::as_str).unwrap_or("invalid reply"))));
        }
        Ok(next)
    }
    /// Reserve the deployment once. Serializing conversions per resource group
    /// is deliberate: no two plans can pledge the same soon-to-be-freed GPU.
    /// An exact retry survives lost replies and Entry restarts. No expiry may
    /// relinquish a reservation while physical work can still be running.
    pub async fn submit(&self, operation_id: &str, plan: ResourcePlan) -> Result<ResourceOperation> {
        validate_id(operation_id)?;
        if let Some(existing) = self.get(operation_id).await? {
            if encode(&existing.plan)? != encode(&plan)? { return Err(invalid("operation ID reused with different plan")); }
            return Ok(existing);
        }
        let inventory = self.inventory().await?.ok_or_else(|| invalid("deployment inventory unavailable"))?;
        if inventory.scope != self.scope { return Err(invalid("resource inventory scope mismatch")); }
        inventory.validate_plan(&plan)?;
        let operation = ResourceOperation {operation_id: operation_id.into(), plan, inventory};
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| redis::Script::new(r#"
local old=redis.call('HGET',KEYS[1],'operation/'..ARGV[1])
if old then
    if old==ARGV[3] then return {'ok',old} end
    return {'conflict'}
end
if redis.call('HEXISTS',KEYS[1],'active')==1 or redis.call('HEXISTS',KEYS[1],'restart_pending')==1 then return {'reserved'} end
if redis.call('HGET',KEYS[1],'inventory')~=ARGV[2] then return {'stale'} end
redis.call('HSET',KEYS[1],'operation/'..ARGV[1],ARGV[3],'active',ARGV[1])
return {'ok',ARGV[3]}
"#));
        let result: Vec<String> = self.pool.invoke_script(
            script,
            vec![self.key.clone()],
            vec![
                operation_id.to_owned(),
                encode(&operation.inventory)?,
                encode(&operation)?,
            ],
        ).await?;
        match result.as_slice() {
            [status, raw] if status == "ok" => decode(raw),
            _ => Err(invalid(format!("resource operation rejected: {}", result.first().map(String::as_str).unwrap_or("invalid reply")))),
        }
    }
}
fn validate_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > 256 { return Err(invalid("invalid resource operation ID")); }
    Ok(())
}


impl ResourceOperations {
    pub async fn set_operation_phase(
        &self,
        operation_id: &str,
        phase: &serde_json::Value,
    ) -> Result<()> {
        validate_id(operation_id)?;
        let payload = serde_json::to_string(phase)
            .map_err(|err| invalid(format!("invalid phase payload: {err}")))?;
        let _: i64 = self
            .pool
            .query_command(
                redis::cmd("HSET")
                    .arg(&self.key)
                    .arg(format!("phase/{operation_id}"))
                    .arg(payload)
                    .clone(),
            )
            .await?;
        Ok(())
    }

    pub async fn operation_phase(
        &self,
        operation_id: &str,
    ) -> Result<Option<serde_json::Value>> {
        validate_id(operation_id)?;
        let raw: Option<String> = self
            .pool
            .query_command(
                redis::cmd("HGET")
                    .arg(&self.key)
                    .arg(format!("phase/{operation_id}"))
                    .clone(),
            )
            .await?;
        Ok(raw.as_deref().and_then(|v| serde_json::from_str(v).ok()))
    }

    pub async fn set_operation_control(
        &self,
        operation_id: &str,
        action: &str,
        reason: Option<&str>,
    ) -> Result<serde_json::Value> {
        validate_id(operation_id)?;
        if !matches!(action, "force_teardown" | "abort") {
            return Err(invalid(format!(
                "unsupported operation control action '{action}' (expected 'force_teardown' or 'abort')"
            )));
        }
        let now = crate::observability::wall_now();
        let control = serde_json::json!({
            "operation_id": operation_id,
            "action": action,
            "reason": reason.unwrap_or(""),
            "requested_at": now,
        });
        let encoded = serde_json::to_string(&control)
            .map_err(|err| invalid(format!("invalid control payload: {err}")))?;
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
if redis.call('HGET',KEYS[1],'active')~=ARGV[1] then return 'not_active' end
if ARGV[2]=='abort' then
    local raw_phase=redis.call('HGET',KEYS[1],'phase/'..ARGV[1])
    if raw_phase then
        local ok,parsed=pcall(cjson.decode,raw_phase)
        if ok and parsed and (parsed.phase=='tearing_down' or parsed.phase=='launching' or parsed.phase=='committing') then
            return 'past_point_of_no_return'
        end
    end
end
redis.call('HSET',KEYS[1],'control/'..ARGV[1],ARGV[3])
return 'ok'
"#,
            )
        });
        let status: String = self
            .pool
            .invoke_script(
                script,
                vec![self.key.clone()],
                vec![operation_id.to_owned(), action.to_owned(), encoded],
            )
            .await?;
        if status == "not_active" {
            return Err(invalid(format!("operation '{operation_id}' is not active")));
        }
        if status == "past_point_of_no_return" {
            return Err(invalid(format!(
                "operation '{operation_id}' already entered physical teardown/launch and cannot be aborted"
            )));
        }
        if status != "ok" {
            return Err(invalid(format!("operation control rejected: {status}")));
        }
        Ok(control)
    }

    pub async fn operation_control(
        &self,
        operation_id: &str,
    ) -> Result<Option<serde_json::Value>> {
        validate_id(operation_id)?;
        let raw: Option<String> = self
            .pool
            .query_command(
                redis::cmd("HGET")
                    .arg(&self.key)
                    .arg(format!("control/{operation_id}"))
                    .clone(),
            )
            .await?;
        Ok(raw.as_deref().and_then(|v| serde_json::from_str(v).ok()))
    }

    pub async fn status_summary(&self) -> Result<serde_json::Value> {
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
local inv = redis.call('HGET', KEYS[1], 'inventory')
local active_id = redis.call('HGET', KEYS[1], 'active')
local op = false
local phase = false
local ctrl = false
if active_id then
    op = redis.call('HGET', KEYS[1], 'operation/' .. active_id)
    phase = redis.call('HGET', KEYS[1], 'phase/' .. active_id)
    ctrl = redis.call('HGET', KEYS[1], 'control/' .. active_id)
end
local last_failure = redis.call('HGET', KEYS[1], 'last_failure')
local restart_pending = redis.call('HGET', KEYS[1], 'restart_pending')
return {inv or false, op or false, phase or false, ctrl or false, last_failure or false, restart_pending or false}
"#,
            )
        });
        let fields: Vec<Option<String>> = self
            .pool
            .invoke_script(script, vec![self.key.clone()], vec![])
            .await?;
        let inventory: Option<DeploymentInventory> = fields
            .first()
            .and_then(|v| v.as_deref())
            .map(decode)
            .transpose()?;
        let active: Option<ResourceOperation> = fields
            .get(1)
            .and_then(|v| v.as_deref())
            .map(decode)
            .transpose()?;
        let active_phase: Option<serde_json::Value> = fields
            .get(2)
            .and_then(|v| v.as_deref())
            .and_then(|value| serde_json::from_str(value).ok());
        let active_control: Option<serde_json::Value> = fields
            .get(3)
            .and_then(|v| v.as_deref())
            .and_then(|value| serde_json::from_str(value).ok());
        let raw_failure = fields.get(4).and_then(|v| v.as_deref());
        let restart_pending = fields.get(5).and_then(|v| v.as_deref());
        let last_failure: Option<serde_json::Value> = raw_failure
            .and_then(|value| serde_json::from_str(value).ok());
        Ok(serde_json::json!({
            "scope": self.scope,
            "inventory": inventory,
            "active": active,
            "active_phase": active_phase,
            "active_control": active_control,
            "last_failure": last_failure,
            "restart_pending": restart_pending,
        }))
    }
    pub async fn record_failure(&self, operation_id: &str, message: &str) -> Result<()> {
        self.record_failure_with_options(operation_id, message, false).await
    }

    /// Record an operation failure.
    ///
    /// When `keep_reserved` is true (e.g., physical teardown or partial
    /// replacement already mutated live cluster state), the failure is stored
    /// under `failure/<op>` and `last_failure`, and `restart_pending` is set so
    /// subsequent conversions cannot silently mutate a diverged inventory until
    /// reconciled. When `keep_reserved` is false (pre-teardown failure), the
    /// active reservation is cleanly released.
    pub async fn record_failure_with_options(
        &self,
        operation_id: &str,
        message: &str,
        keep_reserved: bool,
    ) -> Result<()> {
        validate_id(operation_id)?;
        let entry = serde_json::json!({
            "operation_id": operation_id,
            "error": message,
            "reconciliation_required": keep_reserved,
        });
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
if redis.call('HGET',KEYS[1],'active')~=ARGV[1] then return 'not_active' end
redis.call('HSET',KEYS[1],'failure/'..ARGV[1],ARGV[2],'last_failure',ARGV[2])
redis.call('HDEL',KEYS[1],'active','phase/'..ARGV[1],'control/'..ARGV[1])
if ARGV[3]=='1' then
    redis.call('HSET',KEYS[1],'restart_pending',ARGV[1])
end
return 'ok'
"#,
            )
        });
        let _: String = self
            .pool
            .invoke_script(
                script,
                vec![self.key.clone()],
                vec![
                    operation_id.to_owned(),
                    encode(&entry)?,
                    if keep_reserved { "1" } else { "0" }.to_owned(),
                ],
            )
            .await?;
        Ok(())
    }
    pub async fn release_full_resources_flag(&self) -> bool {
        true
    }
    /// Return true ONLY when `operation_id` recorded a pre-teardown failure
    /// (`reconciliation_required == false`), no completion or `restart_pending`
    /// exists, and `local` is still an exact member of the live inventory.
    pub async fn is_pre_teardown_failure(
        &self,
        operation_id: &str,
        local: &ManagedInstance,
    ) -> Result<bool> {
        validate_id(operation_id)?;
        if local.scope != self.scope {
            return Ok(false);
        }
        static SCRIPT: std::sync::OnceLock<redis::Script> = std::sync::OnceLock::new();
        let script = SCRIPT.get_or_init(|| {
            redis::Script::new(
                r#"
if redis.call('HGET',KEYS[1],'active')==ARGV[1] then return nil end
if redis.call('HEXISTS',KEYS[1],'completion/'..ARGV[1])==1 then return nil end
if redis.call('HEXISTS',KEYS[1],'restart_pending')==1 then return nil end
local failure=redis.call('HGET',KEYS[1],'failure/'..ARGV[1])
if not failure then return nil end
local inv=redis.call('HGET',KEYS[1],'inventory')
if not inv then return nil end
return cjson.encode({failure=failure,inventory=inv})
"#,
            )
        });
        let raw: Option<String> = self
            .pool
            .invoke_script(script, vec![self.key.clone()], vec![operation_id.to_owned()])
            .await?;
        let Some(raw) = raw else {
            return Ok(false);
        };
        let wrapper: serde_json::Value = decode(&raw)?;
        let failure_raw = wrapper.get("failure").and_then(serde_json::Value::as_str).unwrap_or("");
        let inv_raw = wrapper.get("inventory").and_then(serde_json::Value::as_str).unwrap_or("");
        let failure: serde_json::Value = match serde_json::from_str(failure_raw) {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
        if failure.get("reconciliation_required").and_then(serde_json::Value::as_bool) != Some(false) {
            return Ok(false);
        }
        let inv: DeploymentInventory = match decode(inv_raw) {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
        let Some(member) = inv.instances.get(&local.identity.instance_id) else {
            return Ok(false);
        };
        Ok(encode(member)? == encode(local)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::resource_plan::ReleaseCandidate;

    #[test]
    fn selecting_both_owners_does_not_authorize_shared_device_conversion() {
        let scope = ResourceScope { deployment_id: "deployment".into(), resource_group: "group".into() };
        let device = r#"["node","accelerator","GPU",0]"#.to_owned();
        let resources = ResourceVector { quantities: [(device.clone(), 1)].into() };
        let mut inventory = DeploymentInventory { scope: scope.clone(), version: 1,
            instances: BTreeMap::new(), templates: BTreeMap::new() };
        let mut plan = ResourcePlan { inventory_version: 1, drain_policy: Default::default(),
            remove: Vec::new(), add: Vec::new() };
        for role in ["prefill", "decode"] {
            let identity = InstanceVersion { instance_id: role.into(), boot_id: "boot".into() };
            inventory.instances.insert(role.into(), ManagedInstance { scope: scope.clone(),
                identity: identity.clone(), role: role.into(), resources: resources.clone(),
                exclusive_resources: [device.clone()].into(), execution: None });
            plan.remove.push(ReleaseCandidate { instance: identity, resources: resources.clone() });
        }
        assert!(inventory.validate_plan(&plan).is_err());
        plan.remove.pop();
        assert!(inventory.validate_plan(&plan).is_err());
        inventory.instances.remove("decode");
        inventory.validate_plan(&plan).unwrap();
        inventory.instances.get_mut("prefill").unwrap().scope.resource_group = "other".into();
        assert!(inventory.validate_plan(&plan).is_err());
    }

    #[test]
    fn redis_status_summary_reads_inventory_active_phase_and_control_atomically() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let dir = tempfile::tempdir().unwrap();
        let Ok(child) = std::process::Command::new("redis-server")
            .arg("--port")
            .arg(port.to_string())
            .arg("--bind")
            .arg("127.0.0.1")
            .arg("--save")
            .arg("")
            .arg("--appendonly")
            .arg("no")
            .arg("--dir")
            .arg(dir.path())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        else {
            return;
        };
        struct Guard(std::process::Child);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let url = format!("redis://127.0.0.1:{port}/0");
        let mut ready = false;
        for _ in 0..50 {
            if let Ok(client) = redis::Client::open(url.as_str()) {
                if let Ok(mut conn) = client.get_connection() {
                    if redis::cmd("PING").query::<String>(&mut conn).as_deref() == Ok("PONG") {
                        ready = true;
                        break;
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let _guard = Guard(child);
        assert!(ready, "ephemeral redis-server failed to start");

        let pool = RedisPool::new(&url, 4).unwrap();
        let scope = ResourceScope {
            deployment_id: "dep-status".into(),
            resource_group: "rg0".into(),
        };
        let ops = ResourceOperations::new(pool, scope.clone()).unwrap();
        let device = r#"["node","accelerator","GPU",0]"#.to_owned();
        let resources = ResourceVector {
            quantities: [(device.clone(), 1)].into(),
        };
        let mut inventory = DeploymentInventory {
            scope: scope.clone(),
            version: 0,
            instances: BTreeMap::new(),
            templates: BTreeMap::new(),
        };
        let identity = InstanceVersion {
            instance_id: "p0".into(),
            boot_id: "b0".into(),
        };
        inventory.instances.insert(
            "p0".into(),
            ManagedInstance {
                scope,
                identity: identity.clone(),
                role: "prefill".into(),
                resources: resources.clone(),
                exclusive_resources: [device].into(),
                execution: None,
            },
        );
        let plan = ResourcePlan {
            inventory_version: 0,
            drain_policy: Default::default(),
            remove: vec![ReleaseCandidate {
                instance: identity,
                resources,
            }],
            add: Vec::new(),
        };
        crate::support::task::block_on(async {
            ops.install_inventory(None, &inventory).await.unwrap();
            ops.submit("op-1", plan).await.unwrap();
            ops.set_operation_phase("op-1", &serde_json::json!({"phase": "draining_wait"}))
                .await
                .unwrap();
            ops.set_operation_control("op-1", "force_teardown", None).await.unwrap();
            let summary = ops.status_summary().await.unwrap();
            assert_eq!(summary["inventory"]["version"], 0);
            assert_eq!(summary["active"]["operation_id"], "op-1");
            assert_eq!(summary["active_phase"]["phase"], "draining_wait");
            assert_eq!(summary["active_control"]["action"], "force_teardown");
            assert!(summary["last_failure"].is_null());
            assert!(summary["restart_pending"].is_null());
        });
    }
}
