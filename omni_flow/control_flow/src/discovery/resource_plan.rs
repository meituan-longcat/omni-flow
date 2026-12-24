//! Pure validation for operator-authored resource changes. No resource owner or
//! executor lives here; inventory and physical completion must come from the
//! native deployment/MM services, never client-supplied dashboard counters.
use std::collections::{BTreeMap, BTreeSet};
use serde::{Deserialize, Serialize};
use super::{DiscoveryError, Result};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceVector {
    /// Keys identify an actual placement domain and resource type. Aggregating
    /// different GPU types or nodes into one "GPU count" is not permitted.
    pub quantities: BTreeMap<String, u64>,
}
impl ResourceVector {
    fn add(&mut self, value:&Self)->Result<()> {
        for (key, amount) in &value.quantities {
            if key.is_empty() {return Err(invalid("empty resource domain"));}
            let current=self.quantities.entry(key.clone()).or_default();
            *current=current.checked_add(*amount).ok_or_else(||invalid("resource total overflow"))?;
        }
        Ok(())
    }
    pub fn covers(&self, demand:&Self)->bool {
        demand.quantities.iter().all(|(key, amount)|self.quantities.get(key).copied().unwrap_or(0)>=*amount)
    }
}
fn invalid(message:&str)->DiscoveryError {DiscoveryError::Invalid(message.into())}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct InstanceVersion {pub instance_id:String,pub boot_id:String}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReleaseCandidate {pub instance:InstanceVersion,pub resources:ResourceVector}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StartDemand {pub role:String,pub resources:ResourceVector}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResourcePlan {
    pub inventory_version:u64,
    #[serde(default)] pub drain_policy:DrainPolicy,
    pub remove:Vec<ReleaseCandidate>,
    pub add:Vec<StartDemand>,
}
impl ResourcePlan {
    /// Quantitative gate only. The executor must additionally reserve exact
    /// instances/placements atomically and verify actual release before start.
    pub fn validate(&self,current_version:u64)->Result<()> {
        self.drain_policy.quiet_period_ms()?;
        if self.inventory_version!=current_version {return Err(invalid("stale resource inventory"));}
        if self.remove.is_empty() {return Err(invalid("resource conversion requires released resources"));}
        let mut identities=BTreeSet::new();
        let mut released=ResourceVector::default();
        for candidate in &self.remove {
            if candidate.instance.instance_id.is_empty() || candidate.instance.boot_id.is_empty()
                || !identities.insert(candidate.instance.instance_id.clone()) {
                return Err(invalid("missing or duplicate release instance"));
            }
            if candidate.resources.quantities.is_empty() {return Err(invalid("unknown release resources"));}
            released.add(&candidate.resources)?;
        }
        let mut required=ResourceVector::default();
        for candidate in &self.add {
            if candidate.role.is_empty() || candidate.resources.quantities.is_empty() {
                return Err(invalid("unknown target role resources"));
            }
            required.add(&candidate.resources)?;
        }
        if !released.covers(&required) {return Err(invalid("added resources exceed compatible released resources"));}
        Ok(())
    }
}

pub const QUIET_PERIOD_MS: u64 = crate::hyperparams::discovery::RESOURCE_QUIET_PERIOD_MS;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct DrainPolicy {pub quiet_period_seconds:u64}
impl Default for DrainPolicy {
    fn default() -> Self {
        Self {
            quiet_period_seconds: crate::hyperparams::discovery::RESOURCE_QUIET_PERIOD_S,
        }
    }
}
impl DrainPolicy {
    pub fn quiet_period_ms(&self)->Result<u64> {
        self.quiet_period_seconds.checked_mul(1000).ok_or_else(||invalid("quiet period overflow"))
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DrainEvidence {
    pub active_requests:u64,
    pub active_sessions:u64,
    pub compute_operations:u64,
    pub business_callbacks:u64,
    pub transfers:u64,
    pub publications:u64,
    pub physical_pins:u64,
    pub instance_references:u64,
    pub admission_closed:bool,
    pub serving_unpublished:bool,
    pub process_exited:bool,
    pub placement_released:bool,
}
impl DrainEvidence {
    /// No live session may be silently orphaned by cleaning its instance.
    pub fn logical_drained(&self)->bool {
        self.active_requests==0 && self.active_sessions==0 && self.compute_operations==0 && self.business_callbacks==0
    }
    pub fn physical_drained(&self)->bool {
        self.transfers==0 && self.publications==0 && self.physical_pins==0
    }
    pub fn reusable(&self)->bool {
        self.admission_closed && self.serving_unpublished && self.logical_drained() && self.physical_drained()
            && self.instance_references==0 && self.process_exited && self.placement_released
    }
}

#[derive(Clone, Debug)]
pub struct DrainWindow {started_ms:u64,last_admitted_ms:u64,quiet_period_ms:u64}
impl DrainWindow {
    /// All timestamps are from the owning service's monotonic clock domain.
    pub fn new(now_ms:u64)->Self {Self {started_ms:now_ms,last_admitted_ms:now_ms,quiet_period_ms:QUIET_PERIOD_MS}}
    /// Snapshot the submitted policy; later UI edits cannot shorten an already
    /// running operation's window without a new validated operation revision.
    pub fn with_policy(now_ms:u64,policy:&DrainPolicy)->Result<Self> {
        Ok(Self {started_ms:now_ms,last_admitted_ms:now_ms,quiet_period_ms:policy.quiet_period_ms()?})
    }
    pub fn record_admitted(&mut self,now_ms:u64)->Result<()> {
        if now_ms<self.last_admitted_ms {return Err(invalid("admission clock moved backwards"));}
        self.last_admitted_ms=now_ms;
        Ok(())
    }
    pub fn may_unpublish(&self,now_ms:u64,evidence:&DrainEvidence)->bool {
        evidence.admission_closed && evidence.logical_drained()
            && now_ms.checked_sub(self.started_ms.max(self.last_admitted_ms)).is_some_and(|elapsed|elapsed>=self.quiet_period_ms)
    }
    pub fn may_release(&self,now_ms:u64,evidence:&DrainEvidence)->bool {
        self.may_unpublish(now_ms,evidence) && evidence.serving_unpublished && evidence.physical_drained()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn resources(node:&str,slots:u64)->ResourceVector {
        ResourceVector {quantities:[(format!("{node}/gpu/h20"),slots)].into()}
    }
    fn plan()->ResourcePlan {
        ResourcePlan {inventory_version:1,drain_policy:Default::default(),remove:vec![ReleaseCandidate {
            instance:InstanceVersion {instance_id:"a".into(),boot_id:"b".into()},resources:resources("node",2)}],
            add:vec![StartDemand {role:"target".into(),resources:resources("node",1)};2]}
    }
    #[test] fn conversion_compares_resources_not_replica_counts() {
        let mut value=plan();assert!(value.validate(1).is_ok());
        value.add.push(value.add[0].clone());assert!(value.validate(1).is_err());
        value.add.clear();assert!(value.validate(1).is_ok());
        value.remove.clear();assert!(value.validate(1).is_err());
    }
    #[test] fn incompatible_placements_duplicates_and_stale_inventory_rejected() {
        let mut value=plan();assert!(value.validate(2).is_err());
        value.add[0].resources=resources("other-node",1);assert!(value.validate(1).is_err());
        value=plan();value.remove.push(value.remove[0].clone());assert!(value.validate(1).is_err());
        value.remove[1].instance.boot_id="different-boot".into();assert!(value.validate(1).is_err());
    }
    #[test] fn quiet_window_is_not_a_force_stop_timeout() {
        let mut window=DrainWindow::new(10);
        let mut evidence=DrainEvidence {admission_closed:true,..Default::default()};
        assert!(!window.may_unpublish(300009,&evidence));assert!(window.may_unpublish(300010,&evidence));
        window.record_admitted(100).unwrap();assert!(!window.may_unpublish(300010,&evidence));
        assert!(window.record_admitted(99).is_err());
        evidence.active_requests=1;assert!(!window.may_unpublish(900000,&evidence));
        evidence.active_requests=0;evidence.active_sessions=1;assert!(!window.may_unpublish(900000,&evidence));
    }
    #[test] fn release_requires_unpublication_and_real_io_fences() {
        let window=DrainWindow::new(0);
        let mut evidence=DrainEvidence {admission_closed:true,..Default::default()};
        assert!(window.may_unpublish(QUIET_PERIOD_MS,&evidence));assert!(!window.may_release(QUIET_PERIOD_MS,&evidence));
        evidence.serving_unpublished=true;evidence.transfers=1;assert!(!window.may_release(QUIET_PERIOD_MS,&evidence));
        evidence.transfers=0;evidence.physical_pins=1;assert!(!window.may_release(QUIET_PERIOD_MS,&evidence));
        evidence.physical_pins=0;assert!(window.may_release(QUIET_PERIOD_MS,&evidence));assert!(!evidence.reusable());
        evidence.process_exited=true;evidence.placement_released=true;assert!(evidence.reusable());
        evidence.instance_references=1;assert!(!evidence.reusable());
    }
    #[test] fn submitted_quiet_period_is_configurable_without_bypassing_fences() {
        let mut policy:DrainPolicy=serde_json::from_str("{}").unwrap();
        assert_eq!(policy.quiet_period_seconds,300);
        policy.quiet_period_seconds=10;
        let window=DrainWindow::with_policy(50,&policy).unwrap();
        policy.quiet_period_seconds=0;
        let mut evidence=DrainEvidence {admission_closed:true,..Default::default()};
        assert!(!window.may_unpublish(10049,&evidence));assert!(window.may_unpublish(10050,&evidence));
        let immediate=DrainWindow::with_policy(50,&policy).unwrap();
        assert!(immediate.may_unpublish(50,&evidence));
        evidence.active_requests=1;assert!(!immediate.may_unpublish(50,&evidence));
        assert!(!immediate.may_release(50,&evidence));
        policy.quiet_period_seconds=u64::MAX;assert!(DrainWindow::with_policy(0,&policy).is_err());
        for raw in [r#"{"quiet_period_seconds":true}"#,r#"{"quiet_period_seconds":-1}"#,r#"{"quiet_period_seconds":0.5}"#] {
            assert!(serde_json::from_str::<DrainPolicy>(raw).is_err());
        }
    }

}
