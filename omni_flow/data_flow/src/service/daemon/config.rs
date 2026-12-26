use crate::{global_param::FileDurability, types::{DataFlowError, Result}};
use serde::{Deserialize, Serialize};
use std::{collections::{HashSet, HashMap}, path::PathBuf};

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ServiceConfig {
    /// Cold destination for graph feedback; never changes downstream L1 policy.
    #[serde(default)]
    pub preload_feedback_tier: PreloadFeedbackTier,
    pub transport: TransportConfig,
    pub socket: PathBuf,
    pub endpoint: String,
    pub namespace: String,
    #[serde(default)]
    pub metadata_domain: Option<String>,
    /// Optional per-release session/registry isolation scope within `namespace`.
    /// Keeps static prefix KV directories and RDMA peer discovery shared across
    /// compatible releases while isolating dynamic MM/session/checkpoint state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_scope: Option<String>,
    /// Environment variable containing the URL; secrets are not logged or
    /// returned by health responses.
    pub redis_url_env: String,
    #[serde(default)]
    pub metadata_mode:crate::global_param::metadata::redis::MetadataMode,
    #[serde(default="default_redis_timeout_ms")]
    pub redis_timeout_ms: u64,
    #[serde(default)]pub matching:crate::global_param::metadata::redis::MatchingConfig,
    /// Recovery smoothing for advisory routing load; rising pressure is immediate.
    #[serde(default="default_load_smoothing_ms")]
    pub load_smoothing_ms:u64,
    #[serde(default="default_heartbeat_ms")]
    pub heartbeat_ms: u64,
    #[serde(default="default_provider_ttl_ms")]
    pub provider_ttl_ms: u64,
    #[serde(default="default_workers")]
    pub workers: usize,
    /// Independent socket limits for Data, Producer and Observation lanes.
    /// Data/Producer admission is independently bounded; execution workers are shared.
    #[serde(default="default_max_connections")]
    pub max_connections: usize,
    /// Concurrent read-only ledger subscriptions across all observation sockets.
    #[serde(default="default_max_observations")]
    pub max_observations:usize,
    #[serde(default="default_control_workers")]
    pub control_workers: usize,
    #[serde(default="default_max_control_connections")]
    pub max_control_connections: usize,
    #[serde(default="default_max_owner_connections")]
    pub max_owner_connections: usize,
    #[serde(default="default_max_frame_bytes")]
    pub max_frame_bytes: usize,
    #[serde(default="default_io_timeout_ms")]
    pub io_timeout_ms: u64,
    /// Demand-offload timeout (ms) before capacity-blocked eviction falls back
    /// to direct tail/prefix-closure eviction (`0` disables timeout fallback).
    #[serde(default="default_offload_timeout_ms")]
    pub offload_timeout_ms: u64,
    /// One startup deadline shared by all members joining a model workspace.
    #[serde(default="default_model_registration_timeout_ms")]
    pub model_registration_timeout_ms:u64,
    pub max_host_bytes: usize,
    #[serde(default="default_global_reference_limit")]
    pub global_reference_limit:usize,
    pub tmp: crate::tmp_param::TmpLimits,
    pub weights: crate::weight_share::WeightLimits,
    #[serde(default="default_sessions")]
    pub sessions: crate::global_param::sessions::SessionLimits,
    #[serde(default)]
    pub transfers: crate::global_param::transfers::TransferLimits,
    #[serde(default)]
    pub resources: Vec<ResourceConfig>,
    #[serde(default)]
    pub pools: Vec<PoolConfig>,
    #[serde(default)]
    pub registration: Option<super::registry::RegistrationLimits>,
    #[serde(default)]
    pub pool_domains: HashMap<String,super::registry::PoolDomain>,
    #[serde(default)]
    pub remote:Option<super::remote::RemoteConfig>,
    /// Optional bounded Host workspace for local canonical layout conversion.
    /// Remote routes retain their explicit remote.staging_pool configuration.
    #[serde(default)]
    pub local_staging_pool:Option<String>,
    #[serde(default)]
    pub tiering:Option<super::tiering::TieringConfig>,
    /// Optional stateless shared external KV cache (e.g. 3FS / shared POSIX)
    /// acting as the last-level cold tier with optional per-model `sub_path`,
    /// TTL and capacity-watermark GC.
    #[serde(default)]
    pub external_kv:Option<crate::memory::ExternalKvConfig>,
    /// Optional ordered list of colder `tmp` backing pools (e.g. `["cpu-tmp", "ssd-tmp"]`)
    /// for asynchronous non-blocking background demotion of cached temporary tensors.
    #[serde(default)]
    pub tmp_cache_tiers: Vec<String>,
    #[serde(default, skip_serializing_if = "crate::memory::DeviceKind::is_default")]
    pub device_kind: crate::memory::DeviceKind}

impl ServiceConfig {
    pub fn effective_device_kind(&self) -> crate::memory::DeviceKind {
        self.pools
            .iter()
            .find_map(|pool| pool.storage.device_kind())
            .unwrap_or(self.device_kind)
    }
}

#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Deserialize,Serialize)]
#[serde(rename_all="lowercase")]
pub enum PreloadFeedbackTier { #[default] L2, L3 }

fn default_load_smoothing_ms()->u64 {300}
fn default_global_reference_limit()->usize {65536}
fn default_redis_timeout_ms()->u64 {5000}
fn default_heartbeat_ms()->u64 {1000}
fn default_provider_ttl_ms()->u64 {120_000}
fn default_workers()->usize {32}
fn default_max_connections()->usize {512}
fn default_control_workers()->usize {8}
fn default_max_control_connections()->usize {64}
fn default_max_owner_connections()->usize {512}
fn default_max_frame_bytes()->usize {omni_native_runtime::DEFAULT_MAX_FRAME_BYTES}
fn default_io_timeout_ms()->u64 {5000}
fn default_offload_timeout_ms()->u64 {
    std::env::var("OMNI_FLOW_DATA_FLOW_OFFLOAD_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v <= crate::global_param::limits::MAX_OFFLOAD_EVICTION_TIMEOUT_MS)
        .unwrap_or(crate::global_param::limits::DEFAULT_OFFLOAD_EVICTION_TIMEOUT_MS)
}
fn default_sessions()->crate::global_param::sessions::SessionLimits {
    crate::global_param::sessions::SessionLimits {max_sessions:1024,max_streams:crate::types::MAX_MODEL_COMPONENTS+64,max_pages_per_session:65536,
        max_retained_pages:262144,max_publication_pages:65536,max_retained_bytes:1024*1024*1024}
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TransportConfig {
    Local,
    Mooncake { library: PathBuf, host: String, port: u16,
        protocol: crate::transfer_engine::Protocol, timeout_ms: u64 }}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceConfig {
    pub name: String, pub parameter: String, pub revision: String, pub schema: String,
    pub layout: String, pub components: Vec<String>,
    #[serde(default)]
    pub component_layouts:std::collections::BTreeMap<String,crate::core::layout::LayoutSpec>,
    #[serde(default)]pub layout_coverage:Option<super::models::ModelCoverage>}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PoolConfig {
    pub name: String, pub slots: usize, pub page_bytes: usize,
    pub storage: PoolStorage,
    #[serde(default)] pub reserved_prefix_slots:usize}

impl PoolConfig {
    pub(super) fn validate_geometry(&self,max_page_bytes:usize)->Result<()> {
        let invalid=||DataFlowError::Invalid("pool geometry/storage declaration".into());
        if self.name.is_empty() || self.name.len()>128 || self.slots==0 || self.slots>1_048_576
            || self.reserved_prefix_slots>=self.slots || self.page_bytes==0 || self.page_bytes>max_page_bytes
            || self.slots.checked_mul(self.page_bytes).is_none() {return Err(invalid());}
        match &self.storage {
            PoolStorage::Device {ordinal,..} if *ordinal>i32::MAX as u32=>Err(invalid()),
            PoolStorage::File {directory,volume,..} if !directory.is_absolute() || volume.is_empty()=>Err(invalid()),
            _=>Ok(())}
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "medium", rename_all = "snake_case", deny_unknown_fields)]
pub enum PoolStorage {
    Host,
    Device {
        ordinal: u32,
        #[serde(default, skip_serializing_if = "crate::memory::DeviceKind::is_default")]
        kind: crate::memory::DeviceKind,
    },
    File { directory: PathBuf, volume: String, durability: FileDurability }}

impl PoolStorage {
    pub fn device(ordinal: u32, kind: crate::memory::DeviceKind) -> Self {
        Self::Device { ordinal, kind }
    }

    pub fn device_kind(&self) -> Option<crate::memory::DeviceKind> {
        match *self {
            Self::Device { kind, .. } => Some(kind),
            Self::Host | Self::File { .. } => None,
        }
    }
}

fn default_model_registration_timeout_ms()->u64 {300_000}

fn default_max_observations()->usize {2048}

impl ServiceConfig {
    pub fn validate(&self) -> Result<()> {
        if self.load_smoothing_ms>60_000 {return Err(DataFlowError::Invalid("load_smoothing_ms must be at most 60000".into()));}
        if self.session_scope.as_deref().is_some_and(|scope| {
            scope.is_empty()
                || scope.len() > 32
                || !scope
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        }) {
            return Err(DataFlowError::Invalid("session_scope must be 1..=32 ASCII [A-Za-z0-9_-] bytes when set".into()));
        }
        self.matching.validate()?;
        self.tmp.validate()?;
        self.weights.validate()?;
        self.sessions.validate()?;
        self.transfers.validate()?;
        if let Some(limits)=&self.registration { limits.validate()?; }
        if let Some(tiering)=&self.tiering {tiering.validate()?;}
        if let Some(external_kv)=&self.external_kv {external_kv.validate()?;}
        if let Some(name)=&self.local_staging_pool {
            if !self.pools.iter().any(|pool|pool.name==*name && matches!(pool.storage,PoolStorage::Host)) {
                return Err(DataFlowError::Invalid("local staging must name a configured Host pool".into()));
            }
            if self.remote.is_some() {
                return Err(DataFlowError::Invalid("local_staging_pool requires a local materializer; use remote.staging_pool for remote routes".into()));
            }
        }
        if let Some(remote)=&self.remote {
            remote.validate()?;
            if remote.namespace!=self.namespace || remote.bind.port()==0 || remote.bind.to_string()!=self.endpoint {
                return Err(DataFlowError::Invalid("remote endpoint must equal explicit MM bind and namespace".into()));
            }
            if !matches!(self.transport,TransportConfig::Mooncake {..}) {return Err(DataFlowError::Invalid("remote MM requires TransferEngine".into()));}
            if let Some(name)=&remote.staging_pool {
                if !self.pools.iter().any(|pool|pool.name==*name && matches!(pool.storage,PoolStorage::Host)) {
                    return Err(DataFlowError::Invalid("remote staging must name a configured Host pool".into()));
                }
            }
            if remote.staging_pool.is_none() && self.pools.iter().any(|pool|match pool.storage {
                PoolStorage::File {..}=>true,
                PoolStorage::Device {..}=>matches!(self.transport,TransportConfig::Mooncake {protocol:crate::transfer_engine::Protocol::Tcp,..}),
                PoolStorage::Host=>false}) {return Err(DataFlowError::Invalid("remote File/TCP-Device pools require Host staging".into()));}
        }
        let invalid = || DataFlowError::Invalid("invalid service configuration or limits".into());
        if let TransportConfig::Mooncake { library, host, timeout_ms, .. } = &self.transport {
            if !library.is_absolute() || !library.is_file() || host.is_empty() || host.len() > 512
                || host.contains('\0') || !(1..=600_000).contains(timeout_ms) { return Err(invalid()); }
        }
        if !(1..=3_600_000).contains(&self.model_registration_timeout_ms) || self.endpoint.is_empty() || self.endpoint.len() > 512 || self.namespace.is_empty() || self.namespace.len() > 512 || self.redis_url_env.is_empty()
            || self.metadata_domain.as_ref().is_some_and(|d|d.is_empty() || d.len()>256)
            || !self.socket.is_absolute() || self.workers == 0 || self.workers > 64
            || !(1..=65536).contains(&self.max_observations)
            || self.max_connections < self.workers || self.max_connections > 1024
            || self.control_workers == 0 || self.control_workers > 8
            || self.max_control_connections < self.control_workers || self.max_control_connections > 128
            || self.max_owner_connections == 0 || self.max_owner_connections > 1024
            || self.max_owner_connections > self.transfers.max_records
            || self.global_reference_limit==0 || self.global_reference_limit>1_048_576
            || !(1024..=omni_native_runtime::DEFAULT_MAX_FRAME_BYTES).contains(&self.max_frame_bytes)
            || !(10..=5000).contains(&self.redis_timeout_ms)
            || !(10..=60_000).contains(&self.heartbeat_ms)
            || !(10..=60_000).contains(&self.io_timeout_ms)
            || self.offload_timeout_ms > crate::global_param::limits::MAX_OFFLOAD_EVICTION_TIMEOUT_MS
            || (self.resources.is_empty() && self.registration.is_none()) || self.resources.len() > 64
            || (self.pools.is_empty() && self.registration.is_none()) || self.pools.len() > 4096 {
            return Err(invalid());
        }
        // heartbeat_batch uses one atomic domain script, or pipelines of 64
        // resource/MM commands. Account for future dynamic registrations too.
        let resources=self.registration.as_ref().map_or(self.resources.len(),|limits|limits.max_resources.max(self.resources.len()));
        let renewal_waves=if self.metadata_domain.is_some() {1} else {(resources+1).div_ceil(64)};
        let renewal_budget = self.heartbeat_ms + 4 * self.redis_timeout_ms * renewal_waves as u64;
        if self.provider_ttl_ms > 600_000 || self.provider_ttl_ms < 2 * renewal_budget { return Err(invalid()); }
        let mut names = HashSet::new(); let mut identities = HashSet::new(); let mut canonical=HashMap::new();
        for resource in &self.resources {
            if let Some(coverage)=&resource.layout_coverage {
                coverage.validate(resource)?;
                // PP stages own disjoint layer components under the same
                // parameter. TP replicas of a layer must still agree on that
                // layer's canonical geometry.
                for (component,layout) in &coverage.declarations[0].canonical_component_layouts {
                    let key=(&resource.parameter,&resource.revision,&resource.schema,component);
                    if canonical.insert(key,layout).is_some_and(|old|old!=layout) {
                        return Err(DataFlowError::Invalid("model canonical component differs across registrations".into()));
                    }
                }
            }
            else if !resource.component_layouts.is_empty() {return Err(DataFlowError::Invalid("typed resource requires explicit complete model coverage".into()));}
            if resource.component_layouts.len()>resource.components.len()
                || resource.component_layouts.keys().any(|name|!resource.components.contains(name)) {return Err(invalid());}
            for spec in resource.component_layouts.values() {
                spec.compile(crate::core::layout::LayoutLimits {max_atoms:65536,max_shards:64,max_page_bytes:1<<30,
                    max_copy_steps:1<<30,max_batch_pages:65536,max_batch_bytes:1<<34})
                    .map_err(|e|DataFlowError::Invalid(e.to_string()))?;
            }
            if [&resource.name, &resource.parameter, &resource.revision, &resource.schema, &resource.layout]
                .iter().any(|s| s.is_empty() || s.len() > 512)
                || resource.components.is_empty() || resource.components.len() > super::models::MAX_MODEL_COMPONENTS
                || resource.components.iter().any(|s| s.is_empty() || s.len() > 512)
                || resource.components.iter().collect::<HashSet<_>>().len() != resource.components.len()
                || !names.insert(&resource.name)
                || !identities.insert((&resource.parameter, &resource.revision, &resource.schema,&resource.layout)) {
                return Err(invalid());
            }
        }
        let mut names = HashSet::new(); let mut host_bytes = 0usize; let mut total_slots = 0usize;
        let mut file_tmp_bytes = 0usize;
        for pool in &self.pools {
            pool.validate_geometry(self.transfers.max_active_bytes)?;
            if !names.insert(&pool.name) {return Err(invalid());}
            let bytes = pool.slots.checked_mul(pool.page_bytes).ok_or_else(invalid)?;
            total_slots = total_slots.checked_add(pool.slots).ok_or_else(invalid)?;
            if total_slots > 16_777_216 {
                return Err(DataFlowError::Invalid(format!(
                    "physical slot metadata budget exceeded: {total_slots} > 16777216; use larger physical pages or reduce declared pool capacity")));
            }
            match &pool.storage {
                PoolStorage::Host => { host_bytes = host_bytes.checked_add(bytes).ok_or_else(invalid)?; }
                PoolStorage::Device { ordinal, .. } => {
                    if *ordinal > i32::MAX as u32 { return Err(invalid()); }
                    // The native backend preallocates four 1 MiB pinned lanes.
                    host_bytes = host_bytes.checked_add(4 * 1024 * 1024).ok_or_else(invalid)?;
                }
                PoolStorage::File { directory, volume, .. } => {
                    if !directory.is_absolute() || !directory.is_dir() || volume.is_empty() { return Err(invalid()); }
                    if self.pool_domains.get(&pool.name) == Some(&super::registry::PoolDomain::Tmp) {
                        file_tmp_bytes = file_tmp_bytes.checked_add(bytes).ok_or_else(invalid)?;
                    }
                }
            }
        }
        if self.pool_domains.keys().any(|name|!names.contains(name)) {return Err(invalid());}
        if !self.tmp_cache_tiers.is_empty() {
            let mut seen_tiers = HashSet::new();
            let mut last_rank = 0u8;
            for tier_pool in &self.tmp_cache_tiers {
                if !seen_tiers.insert(tier_pool.as_str()) {
                    return Err(DataFlowError::Invalid("duplicate pool in tmp_cache_tiers".into()));
                }
                let pool = self.pools.iter().find(|p| p.name == *tier_pool).ok_or_else(|| {
                    DataFlowError::Invalid(format!("tmp_cache_tiers pool {tier_pool:?} not configured"))
                })?;
                if !self.pool_domains.is_empty()
                    && self.pool_domains.get(&pool.name) != Some(&super::registry::PoolDomain::Tmp)
                {
                    return Err(DataFlowError::Invalid(format!(
                        "tmp_cache_tiers pool {tier_pool:?} must belong to tmp domain"
                    )));
                }
                let rank = match pool.storage {
                    PoolStorage::Host => 1u8,
                    PoolStorage::File { .. } => 2u8,
                    PoolStorage::Device { .. } => {
                        return Err(DataFlowError::Invalid(format!(
                            "tmp_cache_tiers pool {tier_pool:?} must be Host or File storage"
                        )));
                    }
                };
                if rank < last_rank {
                    return Err(DataFlowError::Invalid(
                        "tmp_cache_tiers must be ordered warmer-to-colder (Host before File)".into(),
                    ));
                }
                last_rank = rank;
            }
        }
        // Typed tensors use native memory grants, not JSON byte vectors. Frame
        // bounds still apply to every RPC; they are not tensor-size limits.
        let preload_bytes=self.remote.as_ref().map(|remote|remote.preload_metadata_budget()).transpose()?.unwrap_or(0);
        // File/SSD pools in the `tmp` domain reside on disk, not host RAM.
        let host_tmp_budget = self.tmp.capacity_bytes.saturating_sub(file_tmp_bytes);
        let required_host_bytes=host_bytes.checked_add(host_tmp_budget)
            .and_then(|n|n.checked_add(self.weights.capacity_bytes))
            .and_then(|n|n.checked_add(self.sessions.max_retained_bytes))
            .and_then(|n|n.checked_add(preload_bytes))
            .ok_or_else(||DataFlowError::Invalid("host memory budget accounting overflow".into()))?;
        if required_host_bytes>self.max_host_bytes {
            return Err(DataFlowError::Invalid(format!(
                "host memory budget exceeded: required={required_host_bytes} limit={} (pools and pinned staging={host_bytes}, tmp={}, weights={}, sessions={}, preload={preload_bytes})",
                self.max_host_bytes,host_tmp_budget,self.weights.capacity_bytes,self.sessions.max_retained_bytes)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod slot_budget_tests {
    use super::*;
    #[test]
    fn example_budget_is_self_contained_and_does_not_change_daemon_defaults() {
        let text=include_str!("../../../config/service.example.json");
        let directory=tempfile::tempdir().unwrap();
        let mut raw:serde_json::Value=serde_json::from_str(text).unwrap();
        raw["pools"][1]["storage"]["directory"]=serde_json::json!(directory.path());
        let sample:ServiceConfig=serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(sample.sessions.max_retained_bytes,8*1024*1024);
        sample.validate().unwrap();
        raw.as_object_mut().unwrap().remove("sessions");
        raw["max_host_bytes"]=serde_json::json!(2usize*1024*1024*1024);
        let deployment:ServiceConfig=serde_json::from_value(raw).unwrap();
        assert_eq!(deployment.sessions.max_retained_bytes,1024*1024*1024);
        deployment.validate().unwrap();
    }
    #[test]
    fn page_one_is_supported_but_many_layer_slots_keep_the_metadata_bound() {
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        let template=config.pools[0].clone();
        config.pool_domains.clear();
        config.max_host_bytes=1<<30;
        config.pools=(0..56).map(|index| {
            let mut pool=template.clone();pool.name=format!("component-{index}");
            pool.slots=815_840;pool.page_bytes=1;pool.reserved_prefix_slots=1;pool
        }).collect();
        let message=config.validate().unwrap_err().to_string();
        assert!(message.contains("physical slot metadata budget exceeded"),"{message}");
        // A larger page changes only the granularity, not the usable token
        // budget except for the final partial page. No safety limit is raised.
        for pool in &mut config.pools {pool.slots=815_839/64+1;pool.page_bytes=64;}
        config.validate().unwrap();
        assert!(815_839-(815_839/64)*64<64);
        // Small page-one deployments remain a supported native capability.
        for pool in &mut config.pools {pool.slots=1025;pool.page_bytes=1;}
        config.validate().unwrap();
    }
}

#[cfg(test)]
mod remote_route_tests {
    use super::*;
    fn config()->ServiceConfig {
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.pools.retain(|pool|matches!(pool.storage,PoolStorage::Host));
        config.max_host_bytes=1<<30;
        config.endpoint="127.0.0.1:18080".into();
        config.transport=TransportConfig::Mooncake {library:std::env::current_exe().unwrap(),host:"127.0.0.1".into(),port:0,protocol:crate::transfer_engine::Protocol::Tcp,timeout_ms:1000};
        config.remote=Some(super::super::remote::RemoteConfig {bind:config.endpoint.parse().unwrap(),namespace:config.namespace.clone(),
            token_env:"TEST_ONLY_SECRET".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:2,handshake_ms:1000,
            staging_pool:None,preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:0});
        config
    }
    #[test]
    fn feedback_tier_defaults_to_l2_and_rejects_other_media() {
        assert_eq!(config().preload_feedback_tier,PreloadFeedbackTier::L2);
        let mut value=serde_json::to_value(config()).unwrap();
        value["preload_feedback_tier"]=serde_json::json!("l3");
        assert_eq!(serde_json::from_value::<ServiceConfig>(value.clone()).unwrap().preload_feedback_tier,PreloadFeedbackTier::L3);
        value["preload_feedback_tier"]=serde_json::json!("l1");
        assert!(serde_json::from_value::<ServiceConfig>(value).is_err());
    }
    #[test]
    fn remote_host_only_needs_no_staging_but_named_staging_must_be_host() {
        let mut c=config();c.validate().unwrap();
        c.remote.as_mut().unwrap().staging_pool=Some("absent".into());assert!(c.validate().is_err());
        c.remote.as_mut().unwrap().staging_pool=Some(c.pools[0].name.clone());c.validate().unwrap();
        c.pools[0].storage=PoolStorage::device(0,crate::memory::DeviceKind::Cuda);assert!(c.validate().is_err());
    }
    #[test]
    fn local_staging_does_not_override_remote_route_or_host_budget() {
        let mut c=config();
        c.local_staging_pool=Some(c.pools[0].name.clone());
        assert!(c.validate().unwrap_err().to_string().contains("use remote.staging_pool"));
        c.remote=None;
        c.validate().unwrap();
        c.max_host_bytes=1;
        assert!(c.validate().is_err());
    }
    #[test]
    fn tcp_device_requires_staging_before_any_cuda_or_registration_work() {
        let mut c=config();let mut device=c.pools[0].clone();device.name="device".into();device.storage=PoolStorage::device(0,crate::memory::DeviceKind::Cuda);
        c.pools.push(device);assert!(c.validate().is_err());
        c.remote.as_mut().unwrap().staging_pool=Some(c.pools[0].name.clone());c.validate().unwrap();
    }
    #[test]
    fn remote_file_requires_staging_but_local_file_does_not() {
        let mut c=config();let disk=tempfile::tempdir().unwrap();let mut file=c.pools[0].clone();
        file.name="file".into();file.storage=PoolStorage::File {directory:disk.path().into(),volume:"disk".into(),durability:FileDurability::SyncData};
        c.pools.push(file);assert!(c.validate().is_err());
        c.remote=None;c.validate().unwrap();
    }
}


#[cfg(test)]
mod local_staging_tests {
    use super::*;
    #[test]
    fn local_layout_workspace_is_explicit_and_host_backed() {
        let mut c:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        c.pools.retain(|pool|matches!(pool.storage,PoolStorage::Host));
        c.max_host_bytes=1<<30;
        c.validate().unwrap();
        c.local_staging_pool=Some("missing".into());
        assert!(c.validate().unwrap_err().to_string().contains("configured Host"));
        c.local_staging_pool=Some(c.pools[0].name.clone());
        c.validate().unwrap();
        c.pools[0].storage=PoolStorage::device(0,crate::memory::DeviceKind::Cuda);
        assert!(c.validate().unwrap_err().to_string().contains("configured Host"));
    }

    #[test]
    fn pool_storage_device_kind_is_backward_compatible_and_supports_npu() {
        let cuda_storage: PoolStorage = serde_json::from_str(r#"{"medium":"device","ordinal":1}"#).unwrap();
        assert_eq!(cuda_storage, PoolStorage::device(1, crate::memory::DeviceKind::Cuda));
        assert_eq!(serde_json::to_string(&cuda_storage).unwrap(), r#"{"medium":"device","ordinal":1}"#);

        let npu_storage: PoolStorage = serde_json::from_str(r#"{"medium":"device","ordinal":2,"kind":"npu"}"#).unwrap();
        assert_eq!(npu_storage, PoolStorage::device(2, crate::memory::DeviceKind::Npu));
        assert_eq!(serde_json::to_string(&npu_storage).unwrap(), r#"{"medium":"device","ordinal":2,"kind":"npu"}"#);

        let mut cfg: ServiceConfig = serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        cfg.pools.retain(|pool| matches!(pool.storage, PoolStorage::Host));
        assert_eq!(cfg.effective_device_kind(), crate::memory::DeviceKind::Cuda);
        cfg.device_kind = crate::memory::DeviceKind::Npu;
        assert_eq!(cfg.effective_device_kind(), crate::memory::DeviceKind::Npu);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn minimal_service_config_derives_secondary_limits_and_validates() {
        let raw = serde_json::json!({
            "transport": { "kind": "local" },
            "socket": "/tmp/minimal-mm.sock",
            "endpoint": "127.0.0.1:18080",
            "namespace": "minimal-ns",
            "redis_url_env": "OMNI_FLOW_V2_REDIS_URL",
            "max_host_bytes": 2usize * 1024 * 1024 * 1024,
            "tmp": {
                "capacity_bytes": 64 * 1024 * 1024,
                "max_owners": 64,
                "max_outputs_per_owner": 64,
                "max_output_bytes": 64 * 1024 * 1024,
                "max_cache_entries": 256
            },
            "weights": {
                "capacity_bytes": 64 * 1024 * 1024,
                "max_weights": 64,
                "max_weight_bytes": 64 * 1024 * 1024
            },
            "registration": {
                "max_resources": 16,
                "max_pools": 64,
                "max_slots": 65536,
                "max_device_bytes": 1024 * 1024 * 1024,
                "max_file_bytes": 1024 * 1024 * 1024
            }
        });
        let cfg: ServiceConfig = serde_json::from_value(raw).unwrap();
        assert_eq!(cfg.redis_timeout_ms, 5000);
        assert_eq!(cfg.heartbeat_ms, 1000);
        assert_eq!(cfg.provider_ttl_ms, 120_000);
        assert_eq!(cfg.workers, 32);
        assert_eq!(cfg.max_connections, 512);
        assert_eq!(cfg.control_workers, 8);
        assert_eq!(cfg.max_control_connections, 64);
        assert_eq!(cfg.max_owner_connections, 512);
        assert_eq!(cfg.io_timeout_ms, 5000);
        assert_eq!(cfg.offload_timeout_ms, crate::global_param::limits::DEFAULT_OFFLOAD_EVICTION_TIMEOUT_MS);
        assert_eq!(cfg.transfers.workers, 32);
        assert_eq!(cfg.transfers.max_records, crate::global_param::limits::DEFAULT_TABLE_LIMIT);
        assert!(cfg.resources.is_empty());
        assert!(cfg.pools.is_empty());
        cfg.validate().unwrap();
    }

    #[test]
    fn tmp_cache_tiers_validates_ordering_and_excludes_ssd_tmp_from_host_ram_budget() {
        let dir = tempfile::tempdir().unwrap();
        let raw = serde_json::json!({
            "transport": { "kind": "local" },
            "socket": "/tmp/tiered-tmp-mm.sock",
            "endpoint": "127.0.0.1:18081",
            "namespace": "tiered-tmp-ns",
            "redis_url_env": "OMNI_FLOW_V2_REDIS_URL",
            "max_host_bytes": 1536usize * 1024 * 1024,
            "pools": [
                { "name": "cpu-tmp", "slots": 16, "page_bytes": 1024 * 1024, "storage": { "medium": "host" } },
                { "name": "ssd-tmp", "slots": 2048, "page_bytes": 1024 * 1024, "storage": { "medium": "file", "directory": dir.path(), "volume": "tmp-ssd", "durability": "buffered" } }
            ],
            "pool_domains": { "cpu-tmp": "tmp", "ssd-tmp": "tmp" },
            "tmp_cache_tiers": ["cpu-tmp", "ssd-tmp"],
            "tmp": {
                "capacity_bytes": (16usize + 2048usize) * 1024 * 1024,
                "max_owners": 64,
                "max_outputs_per_owner": 64,
                "max_output_bytes": 64 * 1024 * 1024,
                "max_cache_entries": 65536
            },
            "weights": {
                "capacity_bytes": 16 * 1024 * 1024,
                "max_weights": 16,
                "max_weight_bytes": 16 * 1024 * 1024
            },
            "registration": {
                "max_resources": 16,
                "max_pools": 64,
                "max_slots": 16384,
                "max_device_bytes": 1024 * 1024 * 1024,
                "max_file_bytes": 4usize * 1024 * 1024 * 1024
            }
        });
        let mut cfg: ServiceConfig = serde_json::from_value(raw).unwrap();
        cfg.validate().expect("2 GiB SSD tmp must not fail 1.5 GiB host RAM budget");
        cfg.tmp_cache_tiers = vec!["ssd-tmp".into(), "cpu-tmp".into()];
        assert!(cfg.validate().is_err(), "File before Host must be rejected");
        cfg.tmp_cache_tiers = vec!["cpu-tmp".into(), "cpu-tmp".into()];
        assert!(cfg.validate().is_err(), "duplicate tier pool must be rejected");
    }
}
