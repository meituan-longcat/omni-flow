use crate::global_param::tier_cost::{
    MatchContinuity, PrefixCostConfig, ResidencyPlacement, TierEvictionPolicy,
};
use crate::types::{DataFlowError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct MatchingConfig {
    pub sync_interval_ms:u64,
    pub host_refresh_interval_ms:u64,
    pub max_cached_pages:usize,
    /// Separate bounded writeback capacity from the discovery read cache.
    /// None preserves the legacy max_cached_pages bound.
    #[serde(skip_serializing_if="Option::is_none")]
    pub max_pending_announcements:Option<usize>,
    pub parameters:HashMap<String,MatchPolicy>}
impl Default for MatchingConfig {
    fn default()->Self {Self {sync_interval_ms:250,host_refresh_interval_ms:50,max_cached_pages:65536,max_pending_announcements:None,parameters:HashMap::new()}}
}
#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct MatchPolicy {
    pub require_complete: bool,
    pub remote_min_blocks: usize,
    pub eviction_policy: TierEvictionPolicy,
    pub continuity: MatchContinuity,
    pub placement: ResidencyPlacement,
    pub prefix_cost: PrefixCostConfig,
}
impl Default for MatchPolicy {
    fn default() -> Self {
        Self {
            require_complete: false,
            remote_min_blocks: 0,
            eviction_policy: TierEvictionPolicy::default(),
            continuity: MatchContinuity::default(),
            placement: ResidencyPlacement::default(),
            prefix_cost: PrefixCostConfig::default(),
        }
    }
}
impl MatchingConfig {
    pub fn validate(&self)->Result<()> {
        if !(10..=60000).contains(&self.sync_interval_ms) || !(10..=60000).contains(&self.host_refresh_interval_ms) || self.max_cached_pages==0 || self.max_cached_pages>1_048_576
            || self.max_pending_announcements.is_some_and(|n|n==0 || n>1_048_576)
            || self.parameters.len()>256 || self.parameters.iter().any(|(p,v)|p.is_empty() || p.len()>256 || v.remote_min_blocks>65536) {
            return Err(DataFlowError::Invalid("matching configuration bounds".into()));
        }
        for policy in self.parameters.values() {
            policy.prefix_cost.validate()?;
        }
        Ok(())
    }
}
