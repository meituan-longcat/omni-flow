use super::*;
use crate::core::layout::LayoutSpec;
use crate::global_param::peer_session::{
    dirty_page_range, domain_key_from_pools, ComponentSlots, PeerComponentDescriptor,
    PeerComponentRange, PeerParticipant, PeerSessionKey, PeerSessionMeta, PeerSessionRecord,
    PeerSessionSlotView, PeerSyncMode, PEER_SESSION_DEFAULT_TTL_MS, PEER_SESSION_MAX_PAGES,
    PEER_SESSION_MAX_PEERS, PEER_SESSION_MAX_TTL_MS, PEER_SESSION_MIN_TTL_MS,
};
use crate::global_param::request_refs::RankComponent;
use crate::lifecycle::OwnerToken;
use crate::memory::{Allocation, Completion, LayoutPage, ProducerOutcome, RemoteDescriptor};
use crate::service::models::{self, NativeKvConfig};
use crate::service::registry::PoolDomain;
use crate::service::remote::{
    PeerSessionControlAction, PeerSessionReadItem, PeerSessionReadRequest, PeerSessionReadSelector,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum PeerSessionRequest {
    RegisterSubscribers {
        owner: OwnerToken,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        peers: Vec<PeerParticipant>,
        #[serde(default)]
        foreground_handoff_roles: Vec<String>,
    },
    Ensure {
        owner: OwnerToken,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        target_tokens: usize,
        #[serde(default)]
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        #[serde(default)]
        peers: Vec<PeerParticipant>,
        #[serde(default)]
        allocation_operation: Option<u64>,
        #[serde(default)]
        allocation_start_page: Option<usize>,
        #[serde(default)]
        allocation_wait_ms: Option<u64>,
        #[serde(default)]
        omit_slot_projections: bool,
    },
    SyncRange {
        owner: OwnerToken,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        #[serde(default)]
        domain_key: String,
        token_offset: usize,
        token_len: usize,
        #[serde(default)]
        epoch: u64,
        #[serde(default)]
        sync_mode: PeerSyncMode,
        #[serde(default)]
        meta: PeerSessionMeta,
    },
    Acquire {
        owner: OwnerToken,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        #[serde(default)]
        min_epoch: u64,
        #[serde(default)]
        known_epoch: Option<u64>,
        #[serde(default)]
        known_incarnation: Option<u64>,
        #[serde(default)]
        required_tokens: usize,
        #[serde(default)]
        wait_timeout_ms: Option<u64>,
        #[serde(default)]
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        #[serde(default)]
        peers: Vec<PeerParticipant>,
        #[serde(default)]
        allocation_operation: Option<u64>,
        #[serde(default)]
        allocation_start_page: Option<usize>,
        #[serde(default)]
        allocation_wait_ms: Option<u64>,
        #[serde(default)]
        omit_slot_projections: bool,
    },
    HasPeers {
        owner: OwnerToken,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        kv_config: NativeKvConfig,
    },
    Release {
        owner: OwnerToken,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        #[serde(default)]
        domain_key: String,
        #[serde(default)]
        cancel: bool,
        #[serde(default)]
        reason: String,
        #[serde(default)]
        expected_incarnation: Option<u64>,
    },
    Stats,
}

struct ResolvedComponent {
    resource: String,
    component: String,
    pool: String,
    rank: RankComponent,
    replica_key: ReplicaKey,
    layout_spec: LayoutSpec,
    page_bytes: usize,
    aligned_group: Option<String>,
    token_shard: models::ComponentTokenShard,
    page_stripe: models::PageStripe,
}

fn resolved_domain_key(components: &[ResolvedComponent]) -> String {
    let pools: Vec<String> = components.iter().map(|item| item.pool.clone()).collect();
    domain_key_from_pools(&pools)
}

fn ttl_duration(ttl_ms: Option<u64>) -> Duration {
    let bounded = ttl_ms
        .unwrap_or(PEER_SESSION_DEFAULT_TTL_MS)
        .clamp(PEER_SESSION_MIN_TTL_MS, PEER_SESSION_MAX_TTL_MS);
    Duration::from_millis(bounded)
}

fn target_pages_for_tokens(target_tokens: usize, page_size: usize) -> Result<usize> {
    if page_size == 0 {
        return Err(DataFlowError::Invalid("peer session page_size must be positive".into()));
    }
    let pages = target_tokens.div_ceil(page_size).max(1);
    if pages > PEER_SESSION_MAX_PAGES {
        return Err(DataFlowError::Invalid("peer session target pages exceed limit".into()));
    }
    Ok(pages)
}

use crate::global_param::limits::{PEER_DEFAULT_ALLOCATION_WAIT, PEER_REMOTE_READ_TIMEOUT};

struct PeerCapacityPressureGuard {
    registry: Arc<crate::global_param::peer_session::PeerSessionRegistry>,
    locations: Vec<Location>,
    keep_busy_signal: bool,
}

impl PeerCapacityPressureGuard {
    fn enter(
        registry: Arc<crate::global_param::peer_session::PeerSessionRegistry>,
        locations: Vec<Location>,
    ) -> Self {
        registry.begin_capacity_pressure(&locations);
        Self {
            registry,
            locations,
            keep_busy_signal: true,
        }
    }

    fn clear_busy_signal(&mut self) {
        self.keep_busy_signal = false;
    }
}

impl Drop for PeerCapacityPressureGuard {
    fn drop(&mut self) {
        self.registry
            .end_capacity_pressure(&self.locations, self.keep_busy_signal);
    }
}

fn unique_component_locations(components: &[ResolvedComponent]) -> Vec<Location> {
    let mut seen = BTreeSet::new();
    let mut locations = Vec::with_capacity(components.len());
    for component in components {
        if seen.insert(component.replica_key.location.clone()) {
            locations.push(component.replica_key.location.clone());
        }
    }
    locations
}

fn completion_to_result(completion: Completion) -> Result<()> {
    match completion {
        Completion::Complete => Ok(()),
        Completion::FailedSafe(reason) => Err(DataFlowError::Transfer(reason)),
        Completion::Unavailable(ticket) => Err(DataFlowError::DeviceCapacity(ticket)),
        Completion::Unknown(reason) => Err(DataFlowError::Quarantined(reason)),
    }
}

fn build_layout_pages<F>(
    page_count: usize,
    source_count: usize,
    dst_allocs: &[Allocation],
    mut source_alloc: F,
) -> Vec<LayoutPage>
where
    F: FnMut(usize, usize) -> Allocation,
{
    let mut pages = Vec::with_capacity(page_count);
    for page_offset in 0..page_count {
        let mut src_map = BTreeMap::new();
        for src_idx in 0..source_count {
            src_map.insert(format!("s{src_idx}"), source_alloc(page_offset, src_idx));
        }
        let mut dst_map = BTreeMap::new();
        dst_map.insert("target".to_owned(), dst_allocs[page_offset].clone());
        pages.push(LayoutPage {
            sources: src_map,
            targets: dst_map,
        });
    }
    pages
}

impl ServiceRuntime {
    fn remote_staging_location(&self) -> Result<Option<Location>> {
        self.config
            .remote
            .as_ref()
            .and_then(|remote| remote.staging_pool.as_ref())
            .map(|name| {
                self.registry
                    .pool(name)
                    .map(|pool| self.registry.location(&pool.config))
            })
            .transpose()
    }

    fn resolve_parameter_and_revision_from_kv(
        &self,
        parameter: &str,
        revision: &str,
        kv_config: &NativeKvConfig,
    ) -> Result<(String, String)> {
        if !parameter.is_empty() && !revision.is_empty() {
            return Ok((parameter.to_owned(), revision.to_owned()));
        }
        let resource_name = kv_config
            .components
            .first()
            .and_then(|item| item.resource.as_deref())
            .unwrap_or(kv_config.resource.as_str());
        let (res_parameter, res_revision) = self.registry.resource_identity(resource_name)?;
        let resolved_parameter = if parameter.is_empty() {
            res_parameter
        } else {
            parameter.to_owned()
        };
        let resolved_revision = if revision.is_empty() {
            res_revision
        } else {
            revision.to_owned()
        };
        Ok((resolved_parameter, resolved_revision))
    }

    fn resolve_peer_domain_key_from_kv(
        &self,
        parameter: &str,
        revision: &str,
        kv_config: &NativeKvConfig,
    ) -> Result<String> {
        let mut validated_resources: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut pools: Vec<String> = Vec::new();
        if !kv_config.components.is_empty() {
            pools.reserve(kv_config.components.len());
            for item in &kv_config.components {
                let resource_name = item
                    .resource
                    .as_deref()
                    .unwrap_or(kv_config.resource.as_str());
                if validated_resources.insert(resource_name) {
                    let (res_param, res_rev) = self.registry.resource_identity(resource_name)?;
                    if res_param != parameter || res_rev != revision {
                        return Err(DataFlowError::Invalid(
                            "peer session kv_config resource disagrees with parameter/revision".into(),
                        ));
                    }
                }
                pools.push(item.pool.clone());
            }
        } else {
            let pool_name = kv_config.pool.as_deref().ok_or_else(|| {
                DataFlowError::Invalid("peer session kv_config requires pool or components".into())
            })?;
            let (res_param, res_rev) = self.registry.resource_identity(&kv_config.resource)?;
            if res_param != parameter || res_rev != revision {
                return Err(DataFlowError::Invalid(
                    "peer session kv_config resource disagrees with parameter/revision".into(),
                ));
            }
            pools.push(pool_name.to_owned());
        }
        if pools.is_empty() {
            return Err(DataFlowError::Invalid("peer session resolved empty components".into()));
        }
        Ok(domain_key_from_pools(&pools))
    }

    fn bind_borrowed_allocation_to_view(
        &self,
        owner: OwnerToken,
        request: u64,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
        record: &Arc<PeerSessionRecord>,
        kv_config: &NativeKvConfig,
        view: &mut PeerSessionSlotView,
    ) -> Result<()> {
        let Some(operation) = allocation_operation.filter(|value| *value > 0) else {
            return Ok(());
        };
        let start_page = allocation_start_page.unwrap_or(0);
        if start_page >= view.capacity_pages {
            return Ok(());
        }
        let branches_spec = {
            let guard = record.mutable.lock();
            if start_page >= guard.capacity_pages {
                return Ok(());
            }
            let mut specs = Vec::with_capacity(guard.components.len());
            for (branch_idx, component) in guard.components.iter().enumerate() {
                specs.push((
                    branch_idx as u64,
                    component.replica_key.clone(),
                    component.page_bytes,
                    component.allocations[start_page..].to_vec(),
                ));
            }
            specs
        };
        let aligned = kv_config.components.len() > 1 && !kv_config.independent_groups;
        let status = self.transfers.install_borrowed_peer_allocation(
            owner,
            request,
            operation,
            aligned,
            branches_spec,
            &self.global_refs,
        )?;
        view.allocation_operation = Some(operation);
        view.allocation_start_page = Some(start_page);
        view.allocation_receipt = Some(serde_json::to_value(&status)?);
        Ok(())
    }

    fn resolve_peer_components_from_kv(
        &self,
        parameter: &str,
        revision: &str,
        kv_config: &NativeKvConfig,
    ) -> Result<Vec<ResolvedComponent>> {
        let mut rows = Vec::new();
        if !kv_config.components.is_empty() {
            rows.reserve(kv_config.components.len());
            let mut resource_cache: HashMap<&str, crate::service::config::ResourceConfig> = HashMap::new();
            for item in &kv_config.components {
                let resource_name = item
                    .resource
                    .as_deref()
                    .unwrap_or(kv_config.resource.as_str());
                let resource = match resource_cache.entry(resource_name) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let loaded = self.registry.resource(resource_name)?;
                        if loaded.parameter != parameter || loaded.revision != revision {
                            return Err(DataFlowError::Invalid(
                                "peer session kv_config resource disagrees with parameter/revision".into(),
                            ));
                        }
                        entry.insert(loaded)
                    }
                };
                let pool = self.registry.pool(&item.pool)?;
                let replica_key = self.replica(&item.pool, &resource.layout)?;
                let layout_spec = resource
                    .component_layouts
                    .get(&item.component)
                    .cloned()
                    .ok_or_else(|| {
                        DataFlowError::Invalid(format!(
                            "peer session component {} layout missing",
                            item.component
                        ))
                    })?;
                let token_shard = self.replicas.registered_target_token_shard(&replica_key);
                let page_stripe = item
                    .page_stripe
                    .unwrap_or_else(|| self.replicas.registered_target_page_stripe(&replica_key));
                rows.push(ResolvedComponent {
                    resource: resource_name.to_owned(),
                    component: item.component.clone(),
                    pool: item.pool.clone(),
                    rank: item.rank.clone(),
                    replica_key,
                    layout_spec,
                    page_bytes: pool.config.page_bytes,
                    aligned_group: pool.aligned_group.clone(),
                    token_shard,
                    page_stripe,
                });
            }
        } else {
            let pool_name = kv_config.pool.as_deref().ok_or_else(|| {
                DataFlowError::Invalid("peer session kv_config requires pool or components".into())
            })?;
            let resource = self.registry.resource(&kv_config.resource)?;
            if resource.parameter != parameter || resource.revision != revision {
                return Err(DataFlowError::Invalid(
                    "peer session kv_config resource disagrees with parameter/revision".into(),
                ));
            }
            let pool = self.registry.pool(pool_name)?;
            let replica_key = self.replica(pool_name, &resource.layout)?;
            let layout_spec = resource
                .component_layouts
                .get(&kv_config.component)
                .cloned()
                .ok_or_else(|| {
                    DataFlowError::Invalid(format!(
                        "peer session component {} layout missing",
                        kv_config.component
                    ))
                })?;
            let rank = kv_config.rank.clone().unwrap_or(RankComponent {
                rank: 0,
                component: 0,
            });
            let token_shard = self.replicas.registered_target_token_shard(&replica_key);
            let page_stripe = self.replicas.registered_target_page_stripe(&replica_key);
            rows.push(ResolvedComponent {
                resource: kv_config.resource.clone(),
                component: kv_config.component.clone(),
                pool: pool_name.to_owned(),
                rank,
                replica_key,
                layout_spec,
                page_bytes: pool.config.page_bytes,
                aligned_group: pool.aligned_group.clone(),
                token_shard,
                page_stripe,
            });
        }
        if rows.is_empty() {
            return Err(DataFlowError::Invalid("peer session resolved empty components".into()));
        }
        Ok(rows)
    }

    fn resolve_local_model_domains(
        &self,
        parameter: &str,
        revision: &str,
    ) -> Result<Vec<(String, Vec<ResolvedComponent>)>> {
        let manifests = self.registry.models(parameter, revision);
        if !manifests.is_empty() {
            let mut grouped: BTreeMap<String, Vec<ResolvedComponent>> = BTreeMap::new();
            let mut by_replica: BTreeMap<String, Vec<&models::ModelManifest>> = BTreeMap::new();
            for manifest in &manifests {
                let group_id = if let Some(slot_domain) = &manifest.slot_domain {
                    serde_json::to_string(&(manifest.data_parallel_rank, slot_domain))?
                } else if let Some(replica) = &manifest.replica {
                    serde_json::to_string(&(manifest.data_parallel_rank, replica))?
                } else {
                    let mut pools: Vec<String> = manifest
                        .components
                        .iter()
                        .map(|component| component.pool.clone())
                        .collect();
                    pools.sort();
                    serde_json::to_string(&(manifest.data_parallel_rank, pools))?
                };
                by_replica.entry(group_id).or_default().push(manifest);
            }
            for (_, members) in by_replica {
                let mut resolved = Vec::new();
                for manifest in members {
                    for (comp_idx, component) in manifest.components.iter().enumerate() {
                        if !models::is_token_page_group(&component.resource_group) {
                            continue;
                        }
                        let pool = self.registry.pool(&component.pool)?;
                        let replica_key = self.replica(&component.pool, &manifest.resource.layout)?;
                        let domain_key = match component.resource_group.kind {
                            models::ResourceGroupKind::TokenPages => Some("full_attention"),
                            models::ResourceGroupKind::WindowPages => Some("sliding_window"),
                            models::ResourceGroupKind::StateSlots => Some("linear_state"),
                            _ => None,
                        };
                        let token_shard = manifest
                            .parallel_strategy
                            .as_ref()
                            .and_then(|strategy| {
                                domain_key
                                    .and_then(|key| strategy.component_domains.get(key))
                                    .map(|domain| domain.token_shard.clone())
                                    .or_else(|| {
                                        (matches!(
                                            component.resource_group.kind,
                                            models::ResourceGroupKind::TokenPages
                                        ) && strategy.attn_dcp_size > 1)
                                            .then_some(models::ComponentTokenShard::Cyclic {
                                                stride: strategy.attn_dcp_size,
                                                first: strategy.attn_dcp_rank,
                                                interleave_size: 1,
                                            })
                                    })
                            })
                            .unwrap_or_default();
                        resolved.push(ResolvedComponent {
                            resource: manifest.resource.name.clone(),
                            component: component.component.clone(),
                            pool: component.pool.clone(),
                            rank: RankComponent {
                                rank: manifest.rank,
                                component: comp_idx as u32,
                            },
                            replica_key,
                            layout_spec: component.layout.clone(),
                            page_bytes: pool.config.page_bytes,
                            aligned_group: pool.aligned_group.clone(),
                            token_shard,
                            page_stripe: component.effective_page_stripe(),
                        });
                    }
                }
                if !resolved.is_empty() {
                    resolved.sort_by(|left, right| {
                        left.rank
                            .rank
                            .cmp(&right.rank.rank)
                            .then_with(|| left.component.cmp(&right.component))
                            .then_with(|| left.pool.cmp(&right.pool))
                    });
                    let domain_key = resolved_domain_key(&resolved);
                    grouped.insert(domain_key, resolved);
                }
            }
            if !grouped.is_empty() {
                return Ok(grouped.into_iter().collect());
            }
        }
        let mut fallback = Vec::new();
        for resource in &self.config.resources {
            if resource.parameter != parameter || resource.revision != revision {
                continue;
            }
            for (comp_idx, component_name) in resource.components.iter().enumerate() {
                let Some(layout_spec) = resource.component_layouts.get(component_name).cloned() else {
                    continue;
                };
                for pool_cfg in &self.config.pools {
                    if self.config.pool_domains.get(&pool_cfg.name).copied().unwrap_or_default()
                        != PoolDomain::Global
                    {
                        continue;
                    }
                    let Ok(pool) = self.registry.pool(&pool_cfg.name) else {
                        continue;
                    };
                    let Ok(compiled) = layout_spec.compile(models::layout_limits()) else {
                        continue;
                    };
                    if compiled.bytes() != pool.config.page_bytes as u64 {
                        continue;
                    }
                    let Ok(replica_key) = self.replica(&pool.config.name, &resource.layout) else {
                        continue;
                    };
                    fallback.push(ResolvedComponent {
                        resource: resource.name.clone(),
                        component: component_name.clone(),
                        pool: pool.config.name.clone(),
                        rank: RankComponent {
                            rank: 0,
                            component: comp_idx as u32,
                        },
                        replica_key,
                        layout_spec: layout_spec.clone(),
                        page_bytes: pool.config.page_bytes,
                        aligned_group: pool.aligned_group.clone(),
                        token_shard: models::ComponentTokenShard::Full,
                        page_stripe: models::PageStripe::FULL,
                    });
                }
            }
        }
        if fallback.is_empty() {
            return Err(DataFlowError::NotFound(format!(
                "no registered local model domain for {parameter}/{revision}"
            )));
        }
        let mut by_pool = Vec::new();
        for item in fallback {
            let domain_key = domain_key_from_pools(&[item.pool.clone()]);
            by_pool.push((domain_key, vec![item]));
        }
        Ok(by_pool)
    }

    fn allocate_pages_for_components(
        &self,
        components: &[ResolvedComponent],
        count: usize,
    ) -> Result<Vec<Vec<Allocation>>> {
        if count == 0 {
            return Ok(vec![Vec::new(); components.len()]);
        }
        let mut result: Vec<Vec<Allocation>> = vec![Vec::new(); components.len()];
        let mut aligned_buckets: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut unaligned_indices = Vec::new();
        for (index, component) in components.iter().enumerate() {
            if let Some(group) = &component.aligned_group {
                aligned_buckets.entry(group.clone()).or_default().push(index);
            } else {
                unaligned_indices.push(index);
            }
        }
        let mut allocated_flat: Vec<Allocation> = Vec::new();
        let rollback = |transport: &Arc<dyn Transport>, flat: &[Allocation]| {
            if !flat.is_empty() {
                let _ = transport.free_group(flat);
            }
        };
        for (_, indices) in aligned_buckets {
            let requests: Vec<(Location, usize, usize)> = indices
                .iter()
                .map(|&index| {
                    let item = &components[index];
                    (item.replica_key.location.clone(), item.page_bytes, count)
                })
                .collect();
            match self.transport.allocate_aligned_group(&requests) {
                Ok(batches) => {
                    for (index, batch) in indices.into_iter().zip(batches) {
                        allocated_flat.extend(batch.iter().cloned());
                        result[index] = batch;
                    }
                }
                Err(error) => {
                    rollback(&self.transport, &allocated_flat);
                    return Err(error);
                }
            }
        }
        if !unaligned_indices.is_empty() {
            let requests: Vec<(Location, usize, usize)> = unaligned_indices
                .iter()
                .map(|&index| {
                    let item = &components[index];
                    (item.replica_key.location.clone(), item.page_bytes, count)
                })
                .collect();
            match self.transport.allocate_group(&requests) {
                Ok(batches) => {
                    for (index, batch) in unaligned_indices.into_iter().zip(batches) {
                        allocated_flat.extend(batch.iter().cloned());
                        result[index] = batch;
                    }
                }
                Err(error) => {
                    rollback(&self.transport, &allocated_flat);
                    return Err(error);
                }
            }
        }
        Ok(result)
    }

    fn resolve_peer_allocation_wait(
        &self,
        owner_request: Option<(OwnerToken, u64)>,
        is_growth: bool,
        explicit_wait_timeout_ms: Option<u64>,
    ) -> Result<(Option<Arc<crate::lifecycle::RequestScope>>, Duration)> {
        if explicit_wait_timeout_ms.is_some_and(|value| value > 86_400_000) {
            return Err(DataFlowError::Invalid(
                "allocation wait must be within 0..86400000 ms".into(),
            ));
        }
        if let Some((owner, request)) = owner_request {
            if let Some(scope) = self.transfers.try_existing_request_scope(owner, request) {
                scope.check()?;
                if is_growth {
                    scope.mark_allocation_admitted();
                }
                let wait = explicit_wait_timeout_ms
                    .map(Duration::from_millis)
                    .or_else(|| scope.allocation_wait())
                    .unwrap_or(if is_growth {
                        Duration::ZERO
                    } else {
                        PEER_DEFAULT_ALLOCATION_WAIT
                    });
                return Ok((Some(scope), wait));
            }
        }
        let wait = explicit_wait_timeout_ms
            .map(Duration::from_millis)
            .unwrap_or(if is_growth {
                Duration::ZERO
            } else {
                PEER_DEFAULT_ALLOCATION_WAIT
            });
        Ok((None, wait))
    }

    async fn allocate_pages_with_backpressure(
        &self,
        components: &[ResolvedComponent],
        count: usize,
        total_session_pages: usize,
        owner_request: Option<(OwnerToken, u64)>,
        scope: Option<&Arc<crate::lifecycle::RequestScope>>,
        wait_timeout: Duration,
        is_growth: bool,
    ) -> Result<Vec<Vec<Allocation>>> {
        if count == 0 {
            return Ok(vec![Vec::new(); components.len()]);
        }
        let events = self.transfers.capacity_events();
        let mut total_per_location: HashMap<Location, (usize, usize)> = HashMap::new();
        let footprint_pages = total_session_pages.max(count);
        for component in components {
            let entry = total_per_location
                .entry(component.replica_key.location.clone())
                .or_insert((component.page_bytes, 0));
            if entry.0 != component.page_bytes {
                return Err(DataFlowError::Invalid(
                    "peer session component page bytes mismatch on shared pool".into(),
                ));
            }
            entry.1 = entry.1.saturating_add(footprint_pages);
        }
        for (location, (page_bytes, needed)) in &total_per_location {
            events.check_footprint(location, *page_bytes, *needed)?;
        }
        let phase = if is_growth {
            "growth"
        } else {
            "initial admission"
        };
        let started = Instant::now();
        let deadline = (!wait_timeout.is_zero()).then(|| started + wait_timeout);
        let locations = unique_component_locations(components);
        let mut pressure_guard: Option<PeerCapacityPressureGuard> = None;
        let mut reclaimed_once = false;
        loop {
            if self.stopping() {
                return Err(DataFlowError::Stopping);
            }
            if let Some(scope) = scope {
                scope.check()?;
            }
            let observed = events.observe();
            match self.allocate_pages_for_components(components, count) {
                Ok(batches) => {
                    if let Some(guard) = pressure_guard.as_mut() {
                        guard.clear_busy_signal();
                    }
                    return Ok(batches);
                }
                Err(DataFlowError::Capacity(reason)) => {
                    if !reclaimed_once {
                        reclaimed_once = true;
                        let targets: Vec<(ReplicaKey, usize)> = components
                            .iter()
                            .map(|component| (component.replica_key.clone(), count))
                            .collect();
                        let _ = self.transfers.reclaim_capacity_for_targets(&targets).await;
                        continue;
                    }
                    if pressure_guard.is_none() {
                        pressure_guard = Some(PeerCapacityPressureGuard::enter(
                            self.peer_sessions.clone(),
                            locations.clone(),
                        ));
                    }
                    if let Some((owner, request)) = owner_request {
                        if self.transfers.request_capacity_waits_closed(owner, request) {
                            return Err(DataFlowError::Cancelled);
                        }
                    }
                    let Some(limit) = deadline else {
                        return Err(DataFlowError::Busy(format!(
                            "peer session retained allocation {phase} has insufficient capacity: {reason}"
                        )));
                    };
                    if Instant::now() >= limit {
                        return Err(DataFlowError::Busy(format!(
                            "peer session retained allocation {phase} timed out waiting for capacity: {reason}"
                        )));
                    }
                    let now = Instant::now();
                    let mut wake_at = limit;
                    if let Some(handoff_deadline) = self.replicas.earliest_handoff_protection_deadline() {
                        let handoff_wake = handoff_deadline
                            .max(now + Duration::from_millis(20))
                            .min(now + Duration::from_millis(500));
                        wake_at = wake_at.min(handoff_wake);
                    }
                    events.wait_until_async(observed, Some(wake_at)).await;
                    reclaimed_once = false;
                }
                Err(error) => return Err(error),
            }
        }
    }

    async fn ensure_local_record(
        &self,
        session_id: &str,
        parameter: &str,
        revision: &str,
        page_size: usize,
        target_pages: usize,
        ttl: Duration,
        owner: Option<OwnerToken>,
        request_id: Option<u64>,
        explicit_wait_timeout_ms: Option<u64>,
        components: &[ResolvedComponent],
        peers: &[PeerParticipant],
    ) -> Result<(Arc<PeerSessionRecord>, bool, usize)> {
        let domain_key = resolved_domain_key(components);
        let key = PeerSessionKey {
            session_id: session_id.to_owned(),
            parameter: parameter.to_owned(),
            revision: revision.to_owned(),
            domain_key: domain_key.clone(),
        };
        key.validate()?;
        let owner_request = owner.zip(request_id);
        let mut created = false;
        let previous_capacity;
        let record = if let Some(existing) = self.peer_sessions.get(&key) {
            if let Some(owner_token) = owner {
                self.peer_sessions.bind_owner(&key, owner_token);
            }
            existing.touch(owner, Some(ttl.as_millis() as u64));
            if !peers.is_empty() {
                existing.merge_peers(peers);
            }
            previous_capacity = existing.mutable.lock().capacity_pages;
            existing
        } else {
            previous_capacity = 0;
            let (scope, wait_timeout) =
                self.resolve_peer_allocation_wait(owner_request, false, explicit_wait_timeout_ms)?;
            let batches = self
                .allocate_pages_with_backpressure(
                    components,
                    target_pages,
                    target_pages,
                    owner_request,
                    scope.as_ref(),
                    wait_timeout,
                    false,
                )
                .await?;
            if let Some(scope) = scope.as_ref() {
                scope.mark_allocation_admitted();
            }
            let mut slot_components = Vec::with_capacity(components.len());
            for (spec, allocations) in components.iter().zip(batches) {
                slot_components.push(ComponentSlots {
                    resource: spec.resource.clone(),
                    component: spec.component.clone(),
                    pool: spec.pool.clone(),
                    rank: spec.rank.clone(),
                    replica_key: spec.replica_key.clone(),
                    layout_spec: spec.layout_spec.clone(),
                    page_bytes: spec.page_bytes,
                    aligned_group: spec.aligned_group.clone(),
                    token_shard: spec.token_shard.clone(),
                    page_stripe: spec.page_stripe,
                    allocations,
                });
            }
            let candidate = Arc::new(PeerSessionRecord::new(
                key.clone(),
                self.peer_sessions.next_incarnation(),
                page_size,
                slot_components,
                ttl,
                owner,
                peers.to_vec(),
            ));
            let (stored, inserted) = self.peer_sessions.insert_or_get(candidate.clone(), owner);
            if !inserted {
                let unused = candidate.take_all_allocations();
                if !unused.is_empty() {
                    let _ = self.transport.free_group(&unused);
                }
            } else {
                created = true;
            }
            stored
        };
        let delta_pages = {
            let guard = record.mutable.lock();
            match &guard.status {
                crate::global_param::peer_session::PeerSessionStatus::Active => {}
                crate::global_param::peer_session::PeerSessionStatus::Closing => {
                    return Err(DataFlowError::Cancelled);
                }
                crate::global_param::peer_session::PeerSessionStatus::Broken(reason) => {
                    return Err(DataFlowError::Transfer(format!(
                        "peer session broken: {reason}"
                    )));
                }
            }
            if guard.page_size != page_size {
                return Err(DataFlowError::Invalid(format!(
                    "peer session page_size mismatch: existing={} requested={page_size}",
                    guard.page_size
                )));
            }
            target_pages.saturating_sub(guard.capacity_pages)
        };
        if delta_pages > 0 {
            let (scope, wait_timeout) =
                self.resolve_peer_allocation_wait(owner_request, true, explicit_wait_timeout_ms)?;
            let added = self
                .allocate_pages_with_backpressure(
                    components,
                    delta_pages,
                    target_pages,
                    owner_request,
                    scope.as_ref(),
                    wait_timeout,
                    true,
                )
                .await?;
            let mut guard = record.mutable.lock();
            match &guard.status {
                crate::global_param::peer_session::PeerSessionStatus::Active => {
                    let needed_now = target_pages.saturating_sub(guard.capacity_pages);
                    if needed_now == 0 {
                        let flat: Vec<Allocation> = added.into_iter().flatten().collect();
                        drop(guard);
                        if !flat.is_empty() {
                            let _ = self.transport.free_group(&flat);
                        }
                    } else {
                        let mut excess = Vec::new();
                        for (component, mut batch) in guard.components.iter_mut().zip(added) {
                            if batch.len() > needed_now {
                                excess.extend(batch.drain(needed_now..));
                            }
                            component.allocations.extend(batch);
                        }
                        guard.capacity_pages += needed_now;
                        guard.last_activity = Instant::now();
                        drop(guard);
                        if !excess.is_empty() {
                            let _ = self.transport.free_group(&excess);
                        }
                    }
                }
                _ => {
                    let flat: Vec<Allocation> = added.into_iter().flatten().collect();
                    drop(guard);
                    if !flat.is_empty() {
                        let _ = self.transport.free_group(&flat);
                    }
                    return Err(DataFlowError::Cancelled);
                }
            }
        }
        Ok((record, created, previous_capacity))
    }

    fn collect_peer_targets(
        &self,
        session_id: &str,
        parameter: &str,
        revision: &str,
        self_domain_key: &str,
        explicit_peers: &[PeerParticipant],
    ) -> Result<Vec<PeerParticipant>> {
        let mut combined = self
            .peer_sessions
            .subscribers(session_id, parameter, revision);
        for peer in explicit_peers {
            peer.validate()?;
            if !combined
                .iter()
                .any(|existing| existing.same_target(&peer.endpoint, &peer.domain_key))
            {
                combined.push(peer.clone());
            }
        }
        let mut resolved = Vec::new();
        for peer in combined {
            if peer.endpoint == self.config.endpoint {
                if !peer.domain_key.is_empty() {
                    if peer.domain_key != self_domain_key {
                        resolved.push(PeerParticipant {
                            peer_epoch: self.epoch,
                            ..peer
                        });
                    }
                } else {
                    let target_parameter = peer.parameter.as_deref().unwrap_or(parameter);
                    let target_revision = peer.revision.as_deref().unwrap_or(revision);
                    if let Ok(domains) =
                        self.resolve_local_model_domains(target_parameter, target_revision)
                    {
                        for (domain_key, _) in domains {
                            if domain_key == self_domain_key {
                                continue;
                            }
                            if !resolved.iter().any(|existing: &PeerParticipant| {
                                existing.endpoint == self.config.endpoint
                                    && existing.domain_key == domain_key
                            }) {
                                resolved.push(PeerParticipant {
                                    role: peer.role.clone(),
                                    endpoint: self.config.endpoint.clone(),
                                    domain_key,
                                    peer_epoch: self.epoch,
                                    parameter: Some(target_parameter.to_owned()),
                                    revision: Some(target_revision.to_owned()),
                                });
                            }
                        }
                    }
                }
            } else if !resolved
                .iter()
                .any(|existing| existing.same_target(&peer.endpoint, &peer.domain_key))
            {
                resolved.push(peer);
            }
        }
        if resolved.len() > PEER_SESSION_MAX_PEERS {
            return Err(DataFlowError::Invalid("peer session peer count exceeded".into()));
        }
        Ok(resolved)
    }

    fn self_participant(&self, parameter: &str, revision: &str, domain_key: &str) -> PeerParticipant {
        PeerParticipant {
            role: String::new(),
            endpoint: self.config.endpoint.clone(),
            domain_key: domain_key.to_owned(),
            peer_epoch: self.epoch,
            parameter: Some(parameter.to_owned()),
            revision: Some(revision.to_owned()),
        }
    }

    pub(super) async fn dispatch_peer_session(
        self: &Arc<Self>,
        request: PeerSessionRequest,
    ) -> Result<Value> {
        match request {
            PeerSessionRequest::RegisterSubscribers {
                owner,
                request,
                session_id,
                parameter,
                revision,
                peers,
                foreground_handoff_roles,
            } => {
                self.peer_sessions
                    .register_subscribers_for_request(
                        owner,
                        request,
                        &session_id,
                        &parameter,
                        &revision,
                        &self.config.endpoint,
                        peers,
                        foreground_handoff_roles,
                    )?;
                Ok(json!({ "registered": true }))
            }
            PeerSessionRequest::Ensure {
                owner,
                request,
                session_id,
                parameter,
                revision,
                page_size,
                target_tokens,
                ttl_ms,
                kv_config,
                peers,
                allocation_operation,
                allocation_start_page,
                allocation_wait_ms,
                omit_slot_projections,
            } => {
                let (parameter, revision) =
                    self.resolve_parameter_and_revision_from_kv(&parameter, &revision, &kv_config)?;
                let mut view = self
                    .ensure_peer_session_local_and_remote(
                        owner,
                        request,
                        &session_id,
                        &parameter,
                        &revision,
                        page_size,
                        target_tokens,
                        ttl_ms,
                        allocation_wait_ms,
                        &kv_config,
                        &peers,
                        omit_slot_projections,
                    )
                    .await?;
                if allocation_operation.is_some_and(|op| op > 0) {
                    let key = PeerSessionKey {
                        session_id: view.session_id.clone(),
                        parameter: view.parameter.clone(),
                        revision: view.revision.clone(),
                        domain_key: view.domain_key.clone(),
                    };
                    if let Some(record) = self.peer_sessions.get(&key) {
                        self.bind_borrowed_allocation_to_view(
                            owner,
                            request,
                            allocation_operation,
                            allocation_start_page,
                            &record,
                            &kv_config,
                            &mut view,
                        )?;
                    }
                }
                Ok(serde_json::to_value(view)?)
            }
            PeerSessionRequest::SyncRange {
                owner,
                request: _,
                session_id,
                parameter,
                revision,
                domain_key,
                token_offset,
                token_len,
                epoch,
                sync_mode,
                meta,
            } => {
                self.sync_peer_session_range(
                    owner,
                    &session_id,
                    &parameter,
                    &revision,
                    &domain_key,
                    token_offset,
                    token_len,
                    epoch,
                    sync_mode,
                    meta,
                )
                .await
            }
            PeerSessionRequest::Acquire {
                owner,
                request,
                session_id,
                parameter,
                revision,
                page_size,
                min_epoch,
                known_epoch,
                known_incarnation,
                required_tokens,
                wait_timeout_ms,
                ttl_ms,
                kv_config,
                peers,
                allocation_operation,
                allocation_start_page,
                allocation_wait_ms,
                omit_slot_projections,
            } => {
                let (parameter, revision) =
                    self.resolve_parameter_and_revision_from_kv(&parameter, &revision, &kv_config)?;
                let mut view = self
                    .acquire_peer_session(
                        owner,
                        request,
                        &session_id,
                        &parameter,
                        &revision,
                        page_size,
                        min_epoch,
                        known_epoch,
                        known_incarnation,
                        required_tokens,
                        wait_timeout_ms,
                        ttl_ms,
                        allocation_wait_ms,
                        &kv_config,
                        &peers,
                        omit_slot_projections,
                    )
                    .await?;
                if allocation_operation.is_some_and(|op| op > 0) {
                    let key = PeerSessionKey {
                        session_id: view.session_id.clone(),
                        parameter: view.parameter.clone(),
                        revision: view.revision.clone(),
                        domain_key: view.domain_key.clone(),
                    };
                    if let Some(record) = self.peer_sessions.get(&key) {
                        self.bind_borrowed_allocation_to_view(
                            owner,
                            request,
                            allocation_operation,
                            allocation_start_page,
                            &record,
                            &kv_config,
                            &mut view,
                        )?;
                    }
                }
                Ok(serde_json::to_value(view)?)
            }
            PeerSessionRequest::HasPeers {
                owner: _,
                request: _,
                session_id,
                parameter,
                revision,
                kv_config,
            } => {
                let (parameter, revision) =
                    self.resolve_parameter_and_revision_from_kv(&parameter, &revision, &kv_config)?;
                let domain_key =
                    self.resolve_peer_domain_key_from_kv(&parameter, &revision, &kv_config)?;
                let key = PeerSessionKey {
                    session_id: session_id.clone(),
                    parameter: parameter.clone(),
                    revision: revision.clone(),
                    domain_key: domain_key.clone(),
                };
                let active_session = self.peer_sessions.get(&key).is_some();
                let peers = self.collect_peer_targets(
                    &session_id,
                    &parameter,
                    &revision,
                    &domain_key,
                    &[],
                )?;
                let has_peers = active_session || !peers.is_empty();
                Ok(json!({
                    "has_peers": has_peers,
                    "active_session": active_session,
                    "parameter": parameter,
                    "revision": revision,
                    "domain_key": domain_key,
                    "peers": peers,
                }))
            }
            PeerSessionRequest::Release {
                owner: _,
                request: _,
                session_id,
                parameter,
                revision,
                domain_key,
                cancel,
                reason,
                expected_incarnation,
            } => {
                let released = self
                    .release_peer_session_by_selector(
                        &session_id,
                        &parameter,
                        &revision,
                        &domain_key,
                        cancel,
                        if reason.is_empty() {
                            if cancel { "cancelled" } else { "released" }
                        } else {
                            reason.as_str()
                        },
                        true,
                        expected_incarnation,
                    )
                    .await?;
                Ok(json!({ "released": released }))
            }
            PeerSessionRequest::Stats => {
                let (pending_free, quarantined) = self.replicas.deferred_release_counts();
                Ok(json!({
                    "active_sessions": self.peer_sessions.active_count(),
                    "pending_free_allocations": pending_free,
                    "quarantined_allocations": quarantined,
                }))
            }
        }
    }

    async fn ensure_peer_session_local_and_remote(
        self: &Arc<Self>,
        owner: OwnerToken,
        request: u64,
        session_id: &str,
        parameter: &str,
        revision: &str,
        page_size: usize,
        target_tokens: usize,
        ttl_ms: Option<u64>,
        allocation_wait_ms: Option<u64>,
        kv_config: &NativeKvConfig,
        explicit_peers: &[PeerParticipant],
        omit_slot_projections: bool,
    ) -> Result<PeerSessionSlotView> {
        let components = self.resolve_peer_components_from_kv(parameter, revision, kv_config)?;
        let domain_key = resolved_domain_key(&components);
        let target_pages = target_pages_for_tokens(target_tokens, page_size)?;
        let ttl = ttl_duration(ttl_ms);
        let resolved_peers = self.collect_peer_targets(
            session_id,
            parameter,
            revision,
            &domain_key,
            explicit_peers,
        )?;
        let key = PeerSessionKey {
            session_id: session_id.to_owned(),
            parameter: parameter.to_owned(),
            revision: revision.to_owned(),
            domain_key: domain_key.clone(),
        };
        let is_growth_request = self
            .peer_sessions
            .get(&key)
            .is_some_and(|existing| target_pages > existing.mutable.lock().capacity_pages);
        let (_, peer_wait_timeout) =
            self.resolve_peer_allocation_wait(Some((owner, request)), is_growth_request, allocation_wait_ms)?;
        let peer_wait_timeout_ms = peer_wait_timeout.as_millis().min(u64::MAX as u128) as u64;
        let remote_rpc_timeout = peer_wait_timeout
            .saturating_add(Duration::from_millis(self.config.remote.as_ref().map_or(1_000, |cfg| cfg.handshake_ms).max(1_000)))
            .min(Duration::from_secs(600));
        let local_locations = unique_component_locations(&components);
        let caller_descriptor = self.self_participant(parameter, revision, &domain_key);
        if !explicit_peers.is_empty() {
            let _ = self.peer_sessions.register_subscribers(
                session_id,
                parameter,
                revision,
                &self.config.endpoint,
                explicit_peers.to_vec(),
            );
        }
        let mut pre_fanout_peers: Vec<PeerParticipant> = Vec::new();
        let mut deferred_peers: Vec<PeerParticipant> = Vec::new();
        for peer in &resolved_peers {
            if peer.endpoint != self.config.endpoint {
                pre_fanout_peers.push(peer.clone());
            } else {
                deferred_peers.push(peer.clone());
            }
        }
        let local_future = self.ensure_local_record(
            session_id,
            parameter,
            revision,
            page_size,
            target_pages,
            ttl,
            Some(owner),
            Some(request),
            Some(peer_wait_timeout_ms),
            &components,
            &resolved_peers,
        );
        let remote_future = async {
            let mut results: Vec<(PeerParticipant, Result<(u64, Value)>)> =
                Vec::with_capacity(pre_fanout_peers.len());
            for peer in &pre_fanout_peers {
                let peer_parameter = peer.parameter.as_deref().unwrap_or(parameter);
                let peer_revision = peer.revision.as_deref().unwrap_or(revision);
                let action = PeerSessionControlAction::EnsureSlots {
                    session_id: session_id.to_owned(),
                    parameter: peer_parameter.to_owned(),
                    revision: peer_revision.to_owned(),
                    domain_key: peer.domain_key.clone(),
                    page_size,
                    target_pages,
                    ttl_ms: ttl.as_millis() as u64,
                    wait_timeout_ms: Some(peer_wait_timeout_ms),
                    caller: caller_descriptor.clone(),
                    peers: vec![caller_descriptor.clone()],
                };
                let ensure_result = match self.peer_session_client.as_ref() {
                    Some(client) => client
                        .control(&peer.endpoint, peer.peer_epoch, action, Some(remote_rpc_timeout))
                        .await
                        .map(|reply| (reply.epoch, reply.result)),
                    None => Err(DataFlowError::Invalid(
                        "remote peer session client not configured".into(),
                    )),
                };
                let failed = ensure_result.is_err();
                results.push((peer.clone(), ensure_result));
                if failed {
                    break;
                }
            }
            results
        };
        let (local_res, remote_results) = {
            let mut f1 = Box::pin(local_future);
            let mut f2 = Box::pin(remote_future);
            let mut out1 = None;
            let mut out2 = None;
            std::future::poll_fn(|cx| {
                if out1.is_none() {
                    if let std::task::Poll::Ready(val) = std::future::Future::poll(f1.as_mut(), cx) {
                        out1 = Some(val);
                    }
                }
                if out2.is_none() {
                    if let std::task::Poll::Ready(val) = std::future::Future::poll(f2.as_mut(), cx) {
                        out2 = Some(val);
                    }
                }
                if out1.is_some() && out2.is_some() {
                    std::task::Poll::Ready((out1.take().unwrap(), out2.take().unwrap()))
                } else {
                    std::task::Poll::Pending
                }
            })
            .await
        };
        let (record, created, previous_capacity) = match local_res {
            Ok(ok) => ok,
            Err(local_err) => {
                let mut ensured_remote = Vec::new();
                for (peer, res) in remote_results {
                    if let Ok((peer_epoch, value)) = res {
                        let peer_parameter = peer.parameter.as_deref().unwrap_or(parameter);
                        let peer_revision = peer.revision.as_deref().unwrap_or(revision);
                        if let Some(domains) = value.get("domain_keys").and_then(Value::as_array) {
                            for entry in domains {
                                if let Some(remote_domain) = entry.as_str() {
                                    ensured_remote.push(PeerParticipant {
                                        role: peer.role.clone(),
                                        endpoint: peer.endpoint.clone(),
                                        domain_key: remote_domain.to_owned(),
                                        peer_epoch,
                                        parameter: Some(peer_parameter.to_owned()),
                                        revision: Some(peer_revision.to_owned()),
                                    });
                                }
                            }
                        } else {
                            ensured_remote.push(PeerParticipant {
                                peer_epoch,
                                ..peer
                            });
                        }
                    }
                }
                if !ensured_remote.is_empty() && !is_growth_request {
                    let reason = format!("local peer ensure failed: {local_err}");
                    self.fanout_peer_release(&key, &ensured_remote, true, &reason)
                        .await;
                }
                return Err(local_err);
            }
        };
        let mut updated_peers = Vec::new();
        let mut fanout_peers = deferred_peers;
        for peer in record.mutable.lock().peers.iter() {
            if peer.endpoint == self.config.endpoint
                && (peer.domain_key.is_empty() || peer.domain_key == domain_key)
            {
                continue;
            }
            if pre_fanout_peers
                .iter()
                .any(|existing| existing.same_target(&peer.endpoint, &peer.domain_key))
            {
                continue;
            }
            if !fanout_peers
                .iter()
                .any(|existing| existing.same_target(&peer.endpoint, &peer.domain_key))
            {
                fanout_peers.push(peer.clone());
            }
        }
        for (peer, ensure_result) in remote_results {
            let peer_parameter = peer.parameter.as_deref().unwrap_or(parameter);
            let peer_revision = peer.revision.as_deref().unwrap_or(revision);
            match ensure_result {
                Ok((peer_epoch, value)) => {
                    if let Some(domains) = value.get("domain_keys").and_then(Value::as_array) {
                        for entry in domains {
                            if let Some(remote_domain) = entry.as_str() {
                                updated_peers.push(PeerParticipant {
                                    role: peer.role.clone(),
                                    endpoint: peer.endpoint.clone(),
                                    domain_key: remote_domain.to_owned(),
                                    peer_epoch,
                                    parameter: Some(peer_parameter.to_owned()),
                                    revision: Some(peer_revision.to_owned()),
                                });
                            }
                        }
                    } else {
                        updated_peers.push(PeerParticipant {
                            peer_epoch,
                            ..peer
                        });
                    }
                }
                Err(error) => {
                    let is_capacity_pressure = matches!(
                        error,
                        DataFlowError::Busy(_)
                            | DataFlowError::RemoteBusy(_)
                            | DataFlowError::Capacity(_)
                            | DataFlowError::DeviceCapacity(_)
                    );
                    if is_capacity_pressure {
                        self.peer_sessions.record_capacity_pressure(&local_locations);
                    }
                    if created {
                        let reason = format!("peer ensure failed for {}: {error}", peer.endpoint);
                        if is_capacity_pressure {
                            if !updated_peers.is_empty() {
                                self.fanout_peer_release(&record.key, &updated_peers, true, &reason)
                                    .await;
                            }
                            let _ = self
                                .teardown_peer_session_key(&record.key, Some(reason), false)
                                .await;
                        } else {
                            let _ = self
                                .teardown_peer_session_key(&record.key, Some(reason), true)
                                .await;
                        }
                    } else if target_pages > previous_capacity {
                        let excess = record.truncate_capacity(previous_capacity);
                        if !excess.is_empty() {
                            let _ = self.transport.free_group(&excess);
                        }
                        if !is_capacity_pressure || !updated_peers.is_empty() {
                            let reason = format!("peer ensure failed for {}: {error}", peer.endpoint);
                            let _ = self
                                .teardown_peer_session_key(&record.key, Some(reason), true)
                                .await;
                        }
                    }
                    if is_capacity_pressure {
                        return Err(DataFlowError::Busy(format!(
                            "peer session remote capacity unavailable on {}: {error}",
                            peer.endpoint
                        )));
                    }
                    return Err(error);
                }
            }
        }
        for peer in &fanout_peers {
            let peer_parameter = peer.parameter.as_deref().unwrap_or(parameter);
            let peer_revision = peer.revision.as_deref().unwrap_or(revision);
            let action = PeerSessionControlAction::EnsureSlots {
                session_id: session_id.to_owned(),
                parameter: peer_parameter.to_owned(),
                revision: peer_revision.to_owned(),
                domain_key: peer.domain_key.clone(),
                page_size,
                target_pages,
                ttl_ms: ttl.as_millis() as u64,
                wait_timeout_ms: Some(peer_wait_timeout_ms),
                caller: caller_descriptor.clone(),
                peers: vec![caller_descriptor.clone()],
            };
            let ensure_result = if peer.endpoint == self.config.endpoint {
                self.handle_peer_control_action(action).await.map(|value| (self.epoch, value))
            } else {
                let client = self.peer_session_client.as_ref().ok_or_else(|| {
                    DataFlowError::Invalid("remote peer session client not configured".into())
                })?;
                client
                    .control(&peer.endpoint, peer.peer_epoch, action, Some(remote_rpc_timeout))
                    .await
                    .map(|reply| (reply.epoch, reply.result))
            };
            match ensure_result {
                Ok((peer_epoch, value)) => {
                    if let Some(domains) = value.get("domain_keys").and_then(Value::as_array) {
                        for entry in domains {
                            if let Some(remote_domain) = entry.as_str() {
                                updated_peers.push(PeerParticipant {
                                    role: peer.role.clone(),
                                    endpoint: peer.endpoint.clone(),
                                    domain_key: remote_domain.to_owned(),
                                    peer_epoch,
                                    parameter: Some(peer_parameter.to_owned()),
                                    revision: Some(peer_revision.to_owned()),
                                });
                            }
                        }
                    } else {
                        updated_peers.push(PeerParticipant {
                            peer_epoch,
                            ..peer.clone()
                        });
                    }
                }
                Err(error) => {
                    let is_capacity_pressure = matches!(
                        error,
                        DataFlowError::Busy(_)
                            | DataFlowError::RemoteBusy(_)
                            | DataFlowError::Capacity(_)
                            | DataFlowError::DeviceCapacity(_)
                    );
                    if is_capacity_pressure {
                        self.peer_sessions.record_capacity_pressure(&local_locations);
                    }
                    if created {
                        let reason = format!("peer ensure failed for {}: {error}", peer.endpoint);
                        if is_capacity_pressure {
                            if !updated_peers.is_empty() {
                                self.fanout_peer_release(&record.key, &updated_peers, true, &reason)
                                    .await;
                            }
                            let _ = self
                                .teardown_peer_session_key(&record.key, Some(reason), false)
                                .await;
                        } else {
                            let _ = self
                                .teardown_peer_session_key(&record.key, Some(reason), true)
                                .await;
                        }
                    } else if target_pages > previous_capacity {
                        let excess = record.truncate_capacity(previous_capacity);
                        if !excess.is_empty() {
                            let _ = self.transport.free_group(&excess);
                        }
                        if !is_capacity_pressure || !updated_peers.is_empty() {
                            // If earlier peers already grew while a later peer failed (even with
                            // Busy), tear down the session so peer capacities cannot drift or leak.
                            let reason = format!("peer ensure failed for {}: {error}", peer.endpoint);
                            let _ = self
                                .teardown_peer_session_key(&record.key, Some(reason), true)
                                .await;
                        }
                    }
                    if is_capacity_pressure {
                        return Err(DataFlowError::Busy(format!(
                            "peer session remote capacity unavailable on {}: {error}",
                            peer.endpoint
                        )));
                    }
                    return Err(error);
                }
            }
        }
        if !updated_peers.is_empty() {
            record.merge_peers(&updated_peers);
        }
        record.snapshot_view_with_known_epoch_and_options(None, None, omit_slot_projections)
    }

    async fn acquire_peer_session(
        self: &Arc<Self>,
        owner: OwnerToken,
        request: u64,
        session_id: &str,
        parameter: &str,
        revision: &str,
        page_size: usize,
        min_epoch: u64,
        known_epoch: Option<u64>,
        known_incarnation: Option<u64>,
        required_tokens: usize,
        wait_timeout_ms: Option<u64>,
        ttl_ms: Option<u64>,
        allocation_wait_ms: Option<u64>,
        kv_config: &NativeKvConfig,
        explicit_peers: &[PeerParticipant],
        omit_slot_projections: bool,
    ) -> Result<PeerSessionSlotView> {
        let components = self.resolve_peer_components_from_kv(parameter, revision, kv_config)?;
        let domain_key = resolved_domain_key(&components);
        let key = PeerSessionKey {
            session_id: session_id.to_owned(),
            parameter: parameter.to_owned(),
            revision: revision.to_owned(),
            domain_key: domain_key.clone(),
        };
        let record = if let Some(existing) = self.peer_sessions.get(&key) {
            self.peer_sessions.bind_owner(&key, owner);
            existing.touch(Some(owner), ttl_ms);
            existing
        } else if min_epoch > 0 || known_incarnation.is_some() {
            return Err(DataFlowError::Stale(format!(
                "peer session {session_id} missing or closed before requested epoch {min_epoch} (known_incarnation={known_incarnation:?})"
            )));
        } else {
            let target_tokens = required_tokens.max(page_size);
            let _ = self
                .ensure_peer_session_local_and_remote(
                    owner,
                    request,
                    session_id,
                    parameter,
                    revision,
                    page_size,
                    target_tokens,
                    ttl_ms,
                    allocation_wait_ms,
                    kv_config,
                    explicit_peers,
                    omit_slot_projections,
                )
                .await?;
            self.peer_sessions
                .get(&key)
                .ok_or_else(|| DataFlowError::NotFound("peer session vanished during acquire".into()))?
        };
        let timeout = Some(
            wait_timeout_ms
                .map(Duration::from_millis)
                .unwrap_or(crate::global_param::limits::PEER_REMOTE_READ_TIMEOUT),
        );
        let req_scope = self.transfers.try_existing_request_scope(owner, request);
        let wait_started = Instant::now();
        record
            .wait_materialized_with_scope(min_epoch, timeout, req_scope.as_ref())
            .await?;
        let drain_timeout = timeout
            .map(|limit| limit.saturating_sub(wait_started.elapsed()).max(Duration::from_millis(1)))
            .or(Some(crate::global_param::limits::PEER_REMOTE_READ_TIMEOUT));
        record
            .wait_outgoing_drained_with_scope(drain_timeout, req_scope.as_ref())
            .await?;
        if required_tokens > 0 {
            let needed_pages = target_pages_for_tokens(required_tokens, page_size)?;
            let current_pages = record.mutable.lock().capacity_pages;
            if needed_pages > current_pages {
                let _ = self
                    .ensure_peer_session_local_and_remote(
                        owner,
                        request,
                        session_id,
                        parameter,
                        revision,
                        page_size,
                        required_tokens,
                        ttl_ms,
                        allocation_wait_ms,
                        kv_config,
                        explicit_peers,
                        omit_slot_projections,
                    )
                    .await?;
            }
        }
        record.snapshot_view_with_known_epoch_and_options(
            known_epoch,
            known_incarnation,
            omit_slot_projections,
        )
    }

    async fn sync_peer_session_range(
        self: &Arc<Self>,
        owner: OwnerToken,
        session_id: &str,
        parameter: &str,
        revision: &str,
        domain_key: &str,
        token_offset: usize,
        token_len: usize,
        requested_epoch: u64,
        sync_mode: PeerSyncMode,
        meta: PeerSessionMeta,
    ) -> Result<Value> {
        let record = if !domain_key.is_empty() {
            let key = PeerSessionKey {
                session_id: session_id.to_owned(),
                parameter: parameter.to_owned(),
                revision: revision.to_owned(),
                domain_key: domain_key.to_owned(),
            };
            self.peer_sessions
                .get(&key)
                .ok_or_else(|| DataFlowError::NotFound("peer session not found for sync".into()))?
        } else {
            let matches = self
                .peer_sessions
                .find_by_session(session_id, parameter, revision, None);
            if matches.len() != 1 {
                return Err(DataFlowError::Invalid(format!(
                    "peer session sync requires unambiguous domain_key (found {} sessions)",
                    matches.len()
                )));
            }
            matches.into_iter().next().unwrap()
        };
        self.peer_sessions.bind_owner(&record.key, owner);
        record.touch(Some(owner), None);
        let (page_size, capacity_pages, peers, next_epoch) = {
            let mut guard = record.mutable.lock();
            match &guard.status {
                crate::global_param::peer_session::PeerSessionStatus::Active => {}
                crate::global_param::peer_session::PeerSessionStatus::Closing => {
                    return Err(DataFlowError::Cancelled);
                }
                crate::global_param::peer_session::PeerSessionStatus::Broken(reason) => {
                    return Err(DataFlowError::Transfer(format!(
                        "peer session broken: {reason}"
                    )));
                }
            }
            let floor = guard
                .committed_epoch
                .max(guard.materialized_epoch)
                .max(requested_epoch.saturating_sub(1));
            let epoch = if requested_epoch > floor {
                requested_epoch
            } else {
                self.peer_sessions.next_epoch(floor)
            };
            guard.committed_epoch = guard.committed_epoch.max(epoch);
            guard.materialized_epoch = guard.materialized_epoch.max(epoch);
            guard.active_meta.merge_from(&meta);
            guard.pending_meta = guard.active_meta.clone();
            (guard.page_size, guard.capacity_pages, guard.peers.clone(), epoch)
        };
        let (start_page, end_page) = dirty_page_range(token_offset, token_len, page_size)?;
        if end_page > capacity_pages {
            return Err(DataFlowError::Invalid(format!(
                "peer session sync range {start_page}..{end_page} exceeds capacity {capacity_pages}"
            )));
        }
        let source_components = record.component_descriptors()?;
        let mut synced_peers = 0usize;
        for peer in &peers {
            if peer.endpoint == self.config.endpoint
                && (peer.domain_key.is_empty() || peer.domain_key == record.key.domain_key)
            {
                continue;
            }
            let peer_parameter = peer.parameter.as_deref().unwrap_or(parameter);
            let peer_revision = peer.revision.as_deref().unwrap_or(revision);
            let action = PeerSessionControlAction::CommitSync {
                session_id: session_id.to_owned(),
                parameter: peer_parameter.to_owned(),
                revision: peer_revision.to_owned(),
                domain_key: peer.domain_key.clone(),
                source_endpoint: self.config.endpoint.clone(),
                source_epoch: self.epoch,
                source_domain_key: record.key.domain_key.clone(),
                source_components: source_components.clone(),
                token_offset,
                token_len,
                page_size,
                epoch: next_epoch,
                sync_mode,
                meta: meta.clone(),
            };
            let outcome = if peer.endpoint == self.config.endpoint {
                self.handle_peer_control_action(action).await
            } else {
                let client = self.peer_session_client.as_ref().ok_or_else(|| {
                    DataFlowError::Invalid("remote peer session client not configured".into())
                })?;
                let timeout = if matches!(sync_mode, PeerSyncMode::Wait) {
                    Some(Duration::from_secs(120))
                } else {
                    None
                };
                client
                    .control(&peer.endpoint, peer.peer_epoch, action, timeout)
                    .await
                    .map(|reply| reply.result)
            };
            match outcome {
                Ok(_) => {
                    synced_peers += 1;
                }
                Err(error) => {
                    let reason = format!(
                        "peer sync failed for {} (epoch {}): {error}",
                        peer.endpoint, next_epoch
                    );
                    let _ = self
                        .teardown_peer_session_key(&record.key, Some(reason), true)
                        .await;
                    return Err(error);
                }
            }
        }
        Ok(json!({
            "epoch": next_epoch,
            "start_page": start_page,
            "end_page": end_page,
            "synced_peers": synced_peers,
        }))
    }

    pub(super) async fn handle_peer_control_action(
        self: &Arc<Self>,
        action: PeerSessionControlAction,
    ) -> Result<Value> {
        match action {
            PeerSessionControlAction::Ping => Ok(json!({
                "alive": true,
                "endpoint": self.config.endpoint,
                "epoch": self.epoch,
            })),
            PeerSessionControlAction::LookupPages {
                parameter,
                revision,
                schema,
                components,
                page_ids,
            } => {
                let (raw_templates, entries) = self.replicas.describe_ready_replicas_for_peer(
                    &parameter,
                    &revision,
                    &schema,
                    &components,
                    &page_ids,
                )?;
                let templates = raw_templates
                    .into_iter()
                    .map(|(id, provider, epoch, layout, bytes)| {
                        crate::service::remote::PeerLookupReplicaTemplate {
                            id,
                            provider,
                            epoch,
                            layout,
                            bytes,
                        }
                    })
                    .collect();
                let reply = crate::service::remote::PeerLookupReply { templates, entries };
                Ok(serde_json::to_value(reply)?)
            }
            PeerSessionControlAction::AckHandoffExported {
                parameter,
                revision,
                schema,
                components,
                page_ids,
            } => {
                if parameter.is_empty()
                    || revision.is_empty()
                    || schema.is_empty()
                    || components.len() > 4096
                    || page_ids.len() > 4096
                    || components.len().saturating_mul(page_ids.len()) > 262_144
                {
                    return Err(DataFlowError::Invalid("handoff ack bounds".into()));
                }
                let param_arc: Arc<str> = parameter.into();
                let rev_arc: Arc<str> = revision.into();
                let schema_arc: Arc<str> = schema.into();
                let mut pages = Vec::with_capacity(components.len() * page_ids.len());
                for comp in components {
                    let comp_arc: Arc<str> = comp.into();
                    for &page_id in &page_ids {
                        pages.push(PageIdentity {
                            parameter: param_arc.clone(),
                            revision: rev_arc.clone(),
                            schema: schema_arc.clone(),
                            component: comp_arc.clone(),
                            page_id,
                        });
                    }
                }
                self.replicas.note_handoff_pages_exported(&pages);
                Ok(json!({ "acked_pages": pages.len() }))
            }
            PeerSessionControlAction::EnsureSlots {
                session_id,
                parameter,
                revision,
                domain_key,
                page_size,
                target_pages,
                ttl_ms,
                wait_timeout_ms,
                caller,
                mut peers,
            } => {
                if !peers
                    .iter()
                    .any(|entry| entry.same_target(&caller.endpoint, &caller.domain_key))
                {
                    peers.push(caller.clone());
                }
                let local_domains = self.resolve_local_model_domains(&parameter, &revision)?;
                let selected: Vec<(String, Vec<ResolvedComponent>)> = local_domains
                    .into_iter()
                    .filter(|(candidate_key, _)| {
                        if !domain_key.is_empty() {
                            candidate_key == &domain_key
                        } else if caller.endpoint == self.config.endpoint {
                            candidate_key != &caller.domain_key
                        } else {
                            true
                        }
                    })
                    .collect();
                if selected.is_empty() {
                    return Err(DataFlowError::NotFound(format!(
                        "no target local model domain for peer session {session_id} ({parameter}/{revision})"
                    )));
                }
                let ttl = ttl_duration(Some(ttl_ms));
                let mut ensured_records: Vec<(String, Arc<PeerSessionRecord>, bool, usize)> =
                    Vec::with_capacity(selected.len());
                for (target_domain, components) in selected {
                    let filtered_peers: Vec<PeerParticipant> = peers
                        .iter()
                        .filter(|entry| {
                            !(entry.endpoint == self.config.endpoint
                                && (entry.domain_key.is_empty() || entry.domain_key == target_domain))
                        })
                        .cloned()
                        .collect();
                    match self
                        .ensure_local_record(
                        &session_id,
                        &parameter,
                        &revision,
                        page_size,
                        target_pages,
                        ttl,
                        None,
                        None,
                        wait_timeout_ms,
                        &components,
                        &filtered_peers,
                        )
                        .await
                    {
                        Ok((record, created, previous_capacity)) => {
                            record.merge_peers(&filtered_peers);
                            ensured_records.push((target_domain, record, created, previous_capacity));
                        }
                        Err(error) => {
                            for (_, ensured_record, created, previous_capacity) in ensured_records {
                                if created {
                                    let _ = self
                                        .teardown_peer_session_key(&ensured_record.key, None, false)
                                        .await;
                                } else if target_pages > previous_capacity {
                                    let excess = ensured_record.truncate_capacity(previous_capacity);
                                    if !excess.is_empty() {
                                        let _ = self.transport.free_group(&excess);
                                    }
                                }
                            }
                            return Err(error);
                        }
                    }
                }
                let domain_keys: Vec<String> = ensured_records
                    .into_iter()
                    .map(|(domain, _, _, _)| domain)
                    .collect();
                Ok(json!({
                    "ensured": true,
                    "domain_keys": domain_keys,
                    "capacity_pages": target_pages,
                }))
            }
            PeerSessionControlAction::CommitSync {
                session_id,
                parameter,
                revision,
                domain_key,
                source_endpoint,
                source_epoch,
                source_domain_key,
                source_components,
                token_offset,
                token_len,
                page_size,
                epoch,
                sync_mode,
                meta,
            } => {
                let targets = self.peer_sessions.find_by_session(
                    &session_id,
                    &parameter,
                    &revision,
                    (!domain_key.is_empty()).then_some(domain_key.as_str()),
                );
                let targets: Vec<Arc<PeerSessionRecord>> = targets
                    .into_iter()
                    .filter(|record| {
                        !(source_endpoint == self.config.endpoint
                            && record.key.domain_key == source_domain_key)
                    })
                    .collect();
                if targets.is_empty() {
                    return Err(DataFlowError::NotFound(format!(
                        "target peer session not found for commit_sync {session_id}"
                    )));
                }
                let (start_page, end_page) = dirty_page_range(token_offset, token_len, page_size)?;
                for target in &targets {
                    let mut guard = target.mutable.lock();
                    match &guard.status {
                        crate::global_param::peer_session::PeerSessionStatus::Active => {}
                        crate::global_param::peer_session::PeerSessionStatus::Closing => {
                            return Err(DataFlowError::Cancelled);
                        }
                        crate::global_param::peer_session::PeerSessionStatus::Broken(reason) => {
                            return Err(DataFlowError::Transfer(format!(
                                "peer session broken: {reason}"
                            )));
                        }
                    }
                    if end_page > guard.capacity_pages {
                        return Err(DataFlowError::Stale(format!(
                            "target peer session capacity {} smaller than sync end page {end_page}",
                            guard.capacity_pages
                        )));
                    }
                    if epoch > guard.committed_epoch {
                        guard.committed_epoch = epoch;
                    }
                    guard.pending_meta.merge_from(&meta);
                    guard.last_activity = Instant::now();
                }
                match sync_mode {
                    PeerSyncMode::Wait => {
                        for (idx, target) in targets.iter().enumerate() {
                            let pull_res: Result<()> = async {
                                // Serialize Wait and all earlier queued Async epochs under the
                                // same incoming_pull_lane so Wait(epoch=k) or zero-page commits
                                // can never overtake an earlier Async(epoch<k) pull.
                                let lane = target.incoming_pull_lane.lock().await;
                                self.drain_async_peer_pull_before_locked(&lane, target, epoch)
                                    .await?;
                                self.execute_peer_pull_locked(
                                    &lane,
                                    target.clone(),
                                    &source_endpoint,
                                    source_epoch,
                                    &source_domain_key,
                                    &source_components,
                                    start_page,
                                    end_page,
                                    epoch,
                                    meta.clone(),
                                    None,
                                    None,
                                )
                                .await
                            }
                            .await;
                            if let Err(error) = pull_res {
                                let reason = format!(
                                    "wait peer pull failed at epoch {epoch}: {error}"
                                );
                                for failed_target in &targets[idx..] {
                                    let _ = self
                                        .teardown_peer_session_key(
                                            &failed_target.key,
                                            Some(reason.clone()),
                                            true,
                                        )
                                        .await;
                                }
                                return Err(error);
                            }
                        }
                        Ok(json!({ "committed": true, "epoch": epoch, "materialized": true }))
                    }
                    PeerSyncMode::Async => {
                        for (idx, target) in targets.iter().enumerate() {
                            let spawn_result: Result<()> = (|| {
                                let incoming_guard = target.begin_incoming_io()?;
                                let outgoing_guard = if start_page < end_page
                                    && source_endpoint == self.config.endpoint
                                {
                                    let source_key = PeerSessionKey {
                                        session_id: target.key.session_id.clone(),
                                        parameter: target.key.parameter.clone(),
                                        revision: target.key.revision.clone(),
                                        domain_key: source_domain_key.clone(),
                                    };
                                    let source_record = self.peer_sessions.get(&source_key).ok_or_else(|| {
                                        DataFlowError::Stale("local peer session source missing during async sync".into())
                                    })?;
                                    Some(source_record.begin_outgoing_io()?)
                                } else {
                                    None
                                };
                                let item = crate::global_param::peer_session::PendingAsyncPull {
                                    source_endpoint: source_endpoint.clone(),
                                    source_epoch,
                                    source_domain_key: source_domain_key.clone(),
                                    source_components: source_components.clone(),
                                    start_page,
                                    end_page,
                                    epoch,
                                    meta: meta.clone(),
                                    incoming_guard,
                                    outgoing_guard,
                                };
                                let should_spawn = {
                                    let mut q = target.async_pull_queue.lock();
                                    q.pending.insert(epoch, item);
                                    if q.worker_running {
                                        false
                                    } else {
                                        q.worker_running = true;
                                        true
                                    }
                                };
                                if !should_spawn {
                                    return Ok(());
                                }
                                let runtime = self.clone();
                                let target_clone = target.clone();
                                if omni_native_runtime::task::Task::try_spawn_background(async move {
                                    runtime.drain_async_peer_pull_queue(target_clone).await;
                                })
                                .is_err()
                                {
                                    let drained = {
                                        let mut q = target.async_pull_queue.lock();
                                        q.worker_running = false;
                                        std::mem::take(&mut q.pending)
                                    };
                                    drop(drained);
                                    return Err(DataFlowError::Stopping);
                                }
                                Ok(())
                            })();
                            if let Err(error) = spawn_result {
                                let reason = format!("async peer pull admission failed at epoch {epoch}: {error}");
                                for failed_target in &targets[idx..] {
                                    let _ = self
                                        .teardown_peer_session_key(
                                            &failed_target.key,
                                            Some(reason.clone()),
                                            true,
                                        )
                                        .await;
                                }
                                return Err(error);
                            }
                        }
                        Ok(json!({ "committed": true, "epoch": epoch, "materialized": false }))
                    }
                }
            }
            PeerSessionControlAction::ReleaseSession {
                session_id,
                parameter,
                revision,
                domain_key,
                cancel,
                reason,
            } => {
                let released = self
                    .release_peer_session_by_selector(
                        &session_id,
                        &parameter,
                        &revision,
                        &domain_key,
                        cancel,
                        &reason,
                        false,
                        None,
                    )
                    .await?;
                Ok(json!({ "released": released }))
            }
        }
    }

    async fn drain_async_peer_pull_before_locked(
        self: &Arc<Self>,
        lane: &tokio::sync::MutexGuard<'_, ()>,
        target: &Arc<PeerSessionRecord>,
        before_epoch: u64,
    ) -> Result<()> {
        loop {
            let next = {
                let mut q = target.async_pull_queue.lock();
                match q.pending.first_key_value() {
                    Some((&ep, _)) if ep < before_epoch => q.pending.pop_first().map(|(_, item)| item),
                    _ => None,
                }
            };
            let Some(item) = next else {
                return Ok(());
            };
            self.execute_peer_pull_locked(
                lane,
                target.clone(),
                &item.source_endpoint,
                item.source_epoch,
                &item.source_domain_key,
                &item.source_components,
                item.start_page,
                item.end_page,
                item.epoch,
                item.meta,
                Some(item.incoming_guard),
                item.outgoing_guard,
            )
            .await?;
        }
    }

    async fn drain_async_peer_pull_queue(self: &Arc<Self>, target: Arc<PeerSessionRecord>) {
        loop {
            let failure_reason: Option<String> = {
                let lane = target.incoming_pull_lane.lock().await;
                let next = {
                    let mut q = target.async_pull_queue.lock();
                    match q.pending.pop_first() {
                        Some((_, item)) => item,
                        None => {
                            q.worker_running = false;
                            return;
                        }
                    }
                };
                let epoch = next.epoch;
                let result = self
                    .execute_peer_pull_locked(
                        &lane,
                        target.clone(),
                        &next.source_endpoint,
                        next.source_epoch,
                        &next.source_domain_key,
                        &next.source_components,
                        next.start_page,
                        next.end_page,
                        epoch,
                        next.meta,
                        Some(next.incoming_guard),
                        next.outgoing_guard,
                    )
                    .await;
                if let Err(error) = result {
                    let reason = format!("background peer pull failed at epoch {epoch}: {error}");
                    // Mark Broken while holding incoming_pull_lane so no concurrent Wait
                    // waiting on the lane can ever advance past a failed earlier epoch.
                    let _ = target.mark_closing_or_broken(Some(reason.clone()));
                    let remaining = {
                        let mut q = target.async_pull_queue.lock();
                        q.worker_running = false;
                        std::mem::take(&mut q.pending)
                    };
                    drop(remaining);
                    Some(reason)
                } else {
                    None
                }
            };
            if let Some(reason) = failure_reason {
                let _ = self
                    .teardown_peer_session_key(&target.key, Some(reason), true)
                    .await;
                return;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_peer_pull_locked(
        self: &Arc<Self>,
        _pull_lane: &tokio::sync::MutexGuard<'_, ()>,
        target: Arc<PeerSessionRecord>,
        source_endpoint: &str,
        source_epoch: u64,
        source_domain_key: &str,
        source_components: &[PeerComponentDescriptor],
        start_page: usize,
        end_page: usize,
        epoch: u64,
        meta: PeerSessionMeta,
        existing_incoming: Option<crate::global_param::peer_session::PeerIoGuard>,
        existing_outgoing: Option<crate::global_param::peer_session::PeerIoGuard>,
    ) -> Result<()> {
        let _incoming_guard = match existing_incoming {
            Some(guard) => guard,
            None => target.begin_incoming_io()?,
        };
        {
            let guard = target.mutable.lock();
            match &guard.status {
                crate::global_param::peer_session::PeerSessionStatus::Active => {
                    if epoch <= guard.materialized_epoch {
                        return Ok(());
                    }
                }
                crate::global_param::peer_session::PeerSessionStatus::Closing => {
                    return Err(DataFlowError::Cancelled);
                }
                crate::global_param::peer_session::PeerSessionStatus::Broken(reason) => {
                    return Err(DataFlowError::Transfer(format!(
                        "peer session broken: {reason}"
                    )));
                }
            }
        }
        if start_page < end_page {
            let page_count = end_page - start_page;
            let target_rows = target.allocations_for_range(start_page, end_page)?;
            if source_endpoint == self.config.endpoint {
                let source_key = PeerSessionKey {
                    session_id: target.key.session_id.clone(),
                    parameter: target.key.parameter.clone(),
                    revision: target.key.revision.clone(),
                    domain_key: source_domain_key.to_owned(),
                };
                let source_record = self.peer_sessions.get(&source_key).ok_or_else(|| {
                    DataFlowError::Stale("local peer session source missing during sync".into())
                })?;
                let _outgoing_guard = match existing_outgoing {
                    Some(guard) => guard,
                    None => source_record.begin_outgoing_io()?,
                };
                let source_rows = source_record.allocations_for_range(start_page, end_page)?;
                self.copy_local_peer_pages(&source_rows, &target_rows, page_count)
                    .await?;
            } else {
                let _ = existing_outgoing;
                self.pull_remote_peer_pages(
                    &target,
                    source_endpoint,
                    source_epoch,
                    source_domain_key,
                    source_components,
                    &target_rows,
                    start_page,
                    end_page,
                    epoch,
                )
                .await?;
            }
        }
        {
            let mut guard = target.mutable.lock();
            if matches!(
                guard.status,
                crate::global_param::peer_session::PeerSessionStatus::Active
            ) && epoch > guard.materialized_epoch
            {
                guard.materialized_epoch = epoch;
                guard.active_meta.merge_from(&meta);
                guard.last_activity = Instant::now();
            }
        }
        target.state_notify.notify_waiters();
        Ok(())
    }

    async fn copy_local_peer_pages(
        &self,
        source_rows: &[PeerComponentRange],
        target_rows: &[PeerComponentRange],
        page_count: usize,
    ) -> Result<()> {
        let mut by_component_source: BTreeMap<&str, Vec<&PeerComponentRange>> = BTreeMap::new();
        for row in source_rows {
            by_component_source.entry(row.component.as_str()).or_default().push(row);
        }
        let mut direct_copies: Vec<(Allocation, Allocation)> = Vec::new();
        let mut transform_groups: Vec<(
            Vec<LayoutSpec>,
            LayoutSpec,
            Vec<Vec<Allocation>>,
            Vec<Allocation>,
        )> = Vec::new();
        for target_row in target_rows {
            let sources = by_component_source.get(target_row.component.as_str()).ok_or_else(|| {
                DataFlowError::Invalid(format!(
                    "peer session source missing component {}",
                    target_row.component
                ))
            })?;
            let exact = sources
                .iter()
                .find(|src| {
                    src.layout_id == target_row.layout_id
                        && src.layout == target_row.layout
                        && src.token_shard == target_row.token_shard
                        && src.page_stripe == target_row.page_stripe
                })
                .or_else(|| {
                    sources.iter().find(|src| {
                        src.layout == target_row.layout
                            && src.token_shard == target_row.token_shard
                            && src.page_stripe == target_row.page_stripe
                    })
                });
            if let Some(exact) = exact {
                for page_offset in 0..page_count {
                    direct_copies.push((
                        exact.allocations[page_offset].clone(),
                        target_row.allocations[page_offset].clone(),
                    ));
                }
            } else {
                let src_specs: Vec<LayoutSpec> = sources.iter().map(|src| src.layout.clone()).collect();
                let src_allocs: Vec<Vec<Allocation>> =
                    sources.iter().map(|src| src.allocations.clone()).collect();
                transform_groups.push((
                    src_specs,
                    target_row.layout.clone(),
                    src_allocs,
                    target_row.allocations.clone(),
                ));
            }
        }
        self.replicas.execute_copy_waves(&direct_copies).await?;
        for (src_specs, target_spec, src_allocs, dst_allocs) in transform_groups {
            let bound_plan = self
                .replicas
                .bind_materialization_layout(src_specs, target_spec)
                .await?;
            let pages = build_layout_pages(
                page_count,
                src_allocs.len(),
                &dst_allocs,
                |page_offset, src_idx| src_allocs[src_idx][page_offset].clone(),
            );
            self.replicas
                .execute_layout_transform_waves(&bound_plan, &pages)
                .await?;
        }
        Ok(())
    }

    async fn read_remote_into_staging(
        &self,
        target: &PeerSessionRecord,
        stage_loc: &Location,
        sizes: &[usize],
        descriptor: RemoteDescriptor,
        channel: TcpStream,
    ) -> Result<crate::global_param::replicas::StagingBuffers> {
        let mut staging = match self.replicas.reserve_packed_staging(stage_loc, sizes) {
            Ok(buf) => buf,
            Err(DataFlowError::Invalid(_)) => self.replicas.reserve_staging(stage_loc, sizes)?,
            Err(error) => return Err(error),
        };
        staging.arm();
        let cancel = channel.try_clone().ok();
        let read = match unsafe {
            if let Some((slab, slices)) = staging.packed_spans() {
                self.transport
                    .prepare_remote_read_packed(slab, slices, descriptor, channel)
            } else {
                self.transport
                    .prepare_remote_read(staging.allocations(), descriptor, channel)
            }
        } {
            Ok(read) => read,
            Err(error) => {
                staging.fenced();
                if let Some(cancel) = cancel {
                    let _ = omni_native_runtime::io::tcp::write_owned(
                        cancel,
                        b"D".to_vec(),
                        Duration::from_secs(2),
                    )
                    .await;
                }
                return Err(error);
            }
        };
        let outcome = read
            .drive_to_completion(PEER_REMOTE_READ_TIMEOUT, || !target.is_active())
            .await;
        if !matches!(outcome, Completion::Unknown(_)) {
            staging.fenced();
        }
        completion_to_result(outcome)?;
        Ok(staging)
    }

    async fn pull_remote_peer_pages(
        &self,
        target: &Arc<PeerSessionRecord>,
        source_endpoint: &str,
        source_epoch: u64,
        source_domain_key: &str,
        source_components: &[PeerComponentDescriptor],
        target_rows: &[PeerComponentRange],
        start_page: usize,
        end_page: usize,
        epoch: u64,
    ) -> Result<()> {
        let client = self.peer_session_client.as_ref().ok_or_else(|| {
            DataFlowError::Invalid("remote peer session client not configured".into())
        })?;
        let allow_device = self.transport.remote_device_allowed();
        let protocol = self.transport.remote_protocol();
        let page_count = end_page - start_page;
        let staging_location = self.remote_staging_location()?;
        let mut by_component: BTreeMap<&str, Vec<&PeerComponentDescriptor>> = BTreeMap::new();
        for descriptor in source_components {
            by_component
                .entry(descriptor.component.as_str())
                .or_default()
                .push(descriptor);
        }
        let dedup_enabled = crate::service::remote_dedup::remote_pull_dedup_enabled();
        let mut direct_dedup_inputs: Vec<
            crate::service::remote_dedup::DedupTargetInput<
                (&str, usize, usize),
                usize,
                &PeerComponentDescriptor,
            >,
        > = Vec::new();
        let mut transform_dedup_inputs: Vec<
            crate::service::remote_dedup::DedupTargetInput<
                (&str, usize, usize),
                usize,
                Vec<&PeerComponentDescriptor>,
            >,
        > = Vec::new();
        for (row_idx, target_row) in target_rows.iter().enumerate() {
            let sources = by_component.get(target_row.component.as_str()).ok_or_else(|| {
                DataFlowError::Invalid(format!(
                    "remote peer session missing component {}",
                    target_row.component
                ))
            })?;
            let mut matching_sources: Vec<&PeerComponentDescriptor> = sources
                .iter()
                .copied()
                .filter(|src| {
                    src.layout_id == target_row.layout_id
                        && src.layout == target_row.layout
                        && src.token_shard == target_row.token_shard
                        && src.page_stripe == target_row.page_stripe
                })
                .collect();
            if matching_sources.is_empty() {
                matching_sources = sources
                    .iter()
                    .copied()
                    .filter(|src| {
                        src.layout == target_row.layout
                            && src.token_shard == target_row.token_shard
                            && src.page_stripe == target_row.page_stripe
                    })
                    .collect();
            }
            let remote_direct = self.transport.remote_direct(&target_row.location).unwrap_or(false);
            let delivery_domain = crate::service::remote_dedup::DedupDeliveryDomain::from_target(
                &target_row.location.storage,
                remote_direct,
                dedup_enabled,
                row_idx,
            );
            let transfer_bytes = target_row
                .allocations
                .first()
                .map(|alloc| alloc.bytes.saturating_mul(page_count))
                .unwrap_or(0);
            let local_device_hint = crate::service::remote_dedup::storage_device_hint(
                &target_row.location.storage,
            )
            .or(Some(target_row.rank));
            if !matching_sources.is_empty() {
                let candidates = matching_sources
                    .into_iter()
                    .map(|src| crate::service::remote_dedup::DedupSourceCandidate {
                        source_key: format!("{}|r{}|{}", src.component, src.rank, src.layout_id),
                        rank_hint: Some(src.rank),
                        source: src,
                    })
                    .collect();
                direct_dedup_inputs.push(crate::service::remote_dedup::DedupTargetInput {
                    signature: crate::service::remote_dedup::ReplicaPayloadSignature {
                        content: (target_row.component.as_str(), start_page, end_page),
                        layout: crate::service::remote_dedup::LayoutEquivalence::Spec(
                            target_row.layout.clone(),
                        ),
                        token_shard: target_row.token_shard.clone(),
                        page_stripe: target_row.page_stripe,
                        transfer_bytes,
                        delivery_domain,
                    },
                    local_device_hint,
                    target: row_idx,
                    sources: candidates,
                });
            } else {
                let src_key = sources
                    .iter()
                    .map(|s| format!("{}:r{}:{}", s.component, s.rank, s.layout_id))
                    .collect::<Vec<_>>()
                    .join(",");
                transform_dedup_inputs.push(crate::service::remote_dedup::DedupTargetInput {
                    signature: crate::service::remote_dedup::ReplicaPayloadSignature {
                        content: (target_row.component.as_str(), start_page, end_page),
                        layout: crate::service::remote_dedup::LayoutEquivalence::Spec(
                            target_row.layout.clone(),
                        ),
                        token_shard: target_row.token_shard.clone(),
                        page_stripe: target_row.page_stripe,
                        transfer_bytes,
                        delivery_domain: if dedup_enabled
                            && !matches!(
                                target_row.location.storage,
                                crate::memory::StorageMedium::File { .. }
                            ) {
                            crate::service::remote_dedup::DedupDeliveryDomain::DirectDevice
                        } else {
                            crate::service::remote_dedup::DedupDeliveryDomain::NoDedup(row_idx)
                        },
                    },
                    local_device_hint,
                    target: row_idx,
                    sources: vec![crate::service::remote_dedup::DedupSourceCandidate {
                        source_key: src_key,
                        rank_hint: sources.first().map(|s| s.rank),
                        source: sources.clone(),
                    }],
                });
            }
        }

        let pull_started = crate::util::ttft_diagnostics_enabled().then(Instant::now);
        // Bucket direct remote pulls by primary local device so each GPU/NIC
        // executes its TCP handshake, descriptor decode, and GPUDirect RDMA
        // read concurrently across all local NICs; run all local NVLink fanout
        // copies afterwards in one unified multi-GPU batch to avoid RDMA/D2D
        // copy-engine contention on target GPUs.
        let mut direct_by_device: BTreeMap<
            u32,
            (Vec<PeerSessionReadItem>, Vec<Allocation>),
        > = BTreeMap::new();
        let mut fanout_copies: Vec<(Allocation, Allocation)> = Vec::new();
        let mut staged_items: Vec<PeerSessionReadItem> = Vec::new();
        let mut staged_target_groups: Vec<Vec<Allocation>> = Vec::new();
        let mut direct_total_pages = 0usize;
        if !direct_dedup_inputs.is_empty() {
            let plan = crate::service::remote_dedup::plan_remote_replica_dedup(
                direct_dedup_inputs,
                dedup_enabled,
            )?;
            for group in plan.groups {
                let chosen_src = group.chosen_source;
                let primary_row = &target_rows[group.primary];
                let item = PeerSessionReadItem {
                    component: chosen_src.component.clone(),
                    rank: chosen_src.rank,
                    page_idx: start_page,
                    page_count,
                    expected_bytes: chosen_src.page_bytes,
                };
                if matches!(
                    group.delivery_domain,
                    crate::service::remote_dedup::DedupDeliveryDomain::Staged
                ) {
                    staged_items.push(item);
                    for page_offset in 0..page_count {
                        let mut dsts = Vec::with_capacity(1 + group.siblings.len());
                        dsts.push(primary_row.allocations[page_offset].clone());
                        for &sibling_idx in &group.siblings {
                            dsts.push(target_rows[sibling_idx].allocations[page_offset].clone());
                        }
                        staged_target_groups.push(dsts);
                    }
                } else {
                    let dev_bucket = crate::service::remote_dedup::storage_device_hint(
                        &primary_row.location.storage,
                    )
                    .unwrap_or(primary_row.rank);
                    let (dev_items, dev_targets) =
                        direct_by_device.entry(dev_bucket).or_default();
                    dev_items.push(item);
                    dev_targets.extend_from_slice(&primary_row.allocations[..page_count]);
                    direct_total_pages += page_count;
                    for &sibling_idx in &group.siblings {
                        let sibling_row = &target_rows[sibling_idx];
                        for page_offset in 0..page_count {
                            fanout_copies.push((
                                primary_row.allocations[page_offset].clone(),
                                sibling_row.allocations[page_offset].clone(),
                            ));
                        }
                    }
                }
            }
        }
        let mut transform_work: Vec<(
            Vec<&PeerComponentDescriptor>,
            LayoutSpec,
            Vec<Allocation>,
            Vec<Vec<Allocation>>,
        )> = Vec::new();
        if !transform_dedup_inputs.is_empty() {
            let plan = crate::service::remote_dedup::plan_remote_replica_dedup(
                transform_dedup_inputs,
                dedup_enabled,
            )?;
            for group in plan.groups {
                let primary_row = &target_rows[group.primary];
                let sibling_allocs: Vec<Vec<Allocation>> = group
                    .siblings
                    .into_iter()
                    .map(|idx| target_rows[idx].allocations[..page_count].to_vec())
                    .collect();
                transform_work.push((
                    group.chosen_source,
                    primary_row.layout.clone(),
                    primary_row.allocations[..page_count].to_vec(),
                    sibling_allocs,
                ));
            }
        }
        let wave_limit = std::env::var("OMNI_FLOW_PEER_PULL_WAVE_LIMIT")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(crate::service::remote::PEER_SESSION_READ_MAX_PAGES)
            .min(crate::service::remote::PEER_SESSION_READ_MAX_PAGES);
        let max_concurrent_waves = std::env::var("OMNI_FLOW_PEER_PULL_MAX_CONCURRENT_WAVES")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(4usize)
            .min(16usize);
        let mut direct_wave_count = 0usize;
        if !direct_by_device.is_empty() {
            let mut waves: Vec<(Vec<PeerSessionReadItem>, Vec<Allocation>)> = Vec::new();
            for (_, (dev_items, dev_targets)) in direct_by_device {
                let mut cur_items: Vec<PeerSessionReadItem> = Vec::new();
                let mut cur_targets: Vec<Allocation> = Vec::new();
                let mut target_cursor = 0usize;
                for item in dev_items {
                    let mut remaining = item.page_count;
                    let mut cur_page_idx = item.page_idx;
                    while remaining > 0 {
                        let space = wave_limit.saturating_sub(cur_targets.len());
                        if space == 0 {
                            waves.push((
                                std::mem::take(&mut cur_items),
                                std::mem::take(&mut cur_targets),
                            ));
                            continue;
                        }
                        let take = remaining.min(space);
                        cur_items.push(PeerSessionReadItem {
                            component: item.component.clone(),
                            rank: item.rank,
                            page_idx: cur_page_idx,
                            page_count: take,
                            expected_bytes: item.expected_bytes,
                        });
                        cur_targets
                            .extend_from_slice(&dev_targets[target_cursor..target_cursor + take]);
                        target_cursor += take;
                        cur_page_idx += take;
                        remaining -= take;
                    }
                }
                if !cur_items.is_empty() {
                    waves.push((cur_items, cur_targets));
                }
            }
            direct_wave_count = waves.len();
            let mut wave_iter = waves.into_iter();
            loop {
                let batch: Vec<(Vec<PeerSessionReadItem>, Vec<Allocation>)> =
                    wave_iter.by_ref().take(max_concurrent_waves).collect();
                if batch.is_empty() {
                    break;
                }
                let mut futures: Vec<std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + '_>>> =
                    Vec::with_capacity(batch.len());
                for (wave_items, wave_targets) in batch {
                    let staging_location_ref = &staging_location;
                    futures.push(Box::pin(async move {
                        let wave_t0 = pull_started.map(|_| Instant::now());
                        let needs_staging = wave_targets
                            .iter()
                            .any(|alloc| !self.transport.remote_direct(&alloc.location).unwrap_or(false));
                        let selector = PeerSessionReadSelector {
                            session_id: target.key.session_id.clone(),
                            parameter: target.key.parameter.clone(),
                            revision: target.key.revision.clone(),
                            domain_key: source_domain_key.to_owned(),
                            epoch,
                            items: wave_items,
                        };
                        let (descriptor, channel) = client
                            .connect_read(source_endpoint, source_epoch, allow_device, protocol, selector)
                            .await?;
                        let connect_ms = wave_t0.map(|t| t.elapsed().as_secs_f64() * 1000.0);
                        let rdma_t0 = wave_t0.map(|_| Instant::now());
                        if needs_staging {
                            let stage_loc = staging_location_ref.as_ref().ok_or_else(|| {
                                DataFlowError::Invalid("remote peer pull requires Host staging pool".into())
                            })?;
                            let sizes: Vec<usize> = wave_targets.iter().map(|alloc| alloc.bytes).collect();
                            let mut staging = self
                                .read_remote_into_staging(target, stage_loc, &sizes, descriptor, channel)
                                .await?;
                            staging.copy_to(&wave_targets).await?;
                        } else {
                            let cancel = channel.try_clone().ok();
                            let read = match unsafe {
                                self.transport
                                    .prepare_remote_read(&wave_targets, descriptor, channel)
                            } {
                                Ok(read) => read,
                                Err(error) => {
                                    if let Some(cancel) = cancel {
                                        let _ = omni_native_runtime::io::tcp::write_owned(
                                            cancel,
                                            b"D".to_vec(),
                                            Duration::from_secs(2),
                                        )
                                        .await;
                                    }
                                    return Err(error);
                                }
                            };
                            let outcome = read
                                .drive_to_completion(PEER_REMOTE_READ_TIMEOUT, || !target.is_active())
                                .await;
                            if matches!(outcome, Completion::Unknown(_)) {
                                target.retain_quarantined(wave_targets);
                            }
                            completion_to_result(outcome)?;
                        }
                        let rdma_ms = rdma_t0.map(|t| t.elapsed().as_secs_f64() * 1000.0);
                        if let (Some(c_ms), Some(r_ms)) = (connect_ms, rdma_ms) {
                            eprintln!(
                                "[ttft.v2.peer.wave] connect_ms={:.3} rdma_ms={:.3}",
                                c_ms,
                                r_ms,
                            );
                        }
                        Ok(())
                    }));
                }
                let mut outcomes: Vec<Option<Result<()>>> = (0..futures.len()).map(|_| None).collect();
                let results = std::future::poll_fn(|cx| {
                    let mut all_ready = true;
                    for (idx, fut) in futures.iter_mut().enumerate() {
                        if outcomes[idx].is_none() {
                            if let std::task::Poll::Ready(res) = std::future::Future::poll(fut.as_mut(), cx) {
                                outcomes[idx] = Some(res);
                            } else {
                                all_ready = false;
                            }
                        }
                    }
                    if all_ready {
                        std::task::Poll::Ready(
                            outcomes
                                .iter_mut()
                                .map(|slot| slot.take().unwrap())
                                .collect::<Vec<Result<()>>>(),
                        )
                    } else {
                        std::task::Poll::Pending
                    }
                })
                .await;
                for res in results {
                    res?;
                }
            }
        }
        let fanout_started = pull_started.map(|_| Instant::now());
        let direct_fanout_count = fanout_copies.len();
        if !fanout_copies.is_empty() {
            let max_pairs = crate::memory::MAX_COPY_BATCH_PAIRS.max(1);
            for chunk in fanout_copies.chunks(max_pairs) {
                let outcome = self
                    .transport
                    .clone()
                    .copy_replicas_async(chunk.to_vec())
                    .await;
                if matches!(outcome, Completion::Unknown(_)) {
                    let mut affected = Vec::with_capacity(chunk.len() * 2);
                    for (src, dst) in chunk {
                        affected.push(src.clone());
                        affected.push(dst.clone());
                    }
                    target.retain_quarantined(affected);
                }
                completion_to_result(outcome)?;
            }
        }
        let fanout_ms = fanout_started.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        if !staged_items.is_empty() {
            let stage_loc = staging_location.as_ref().ok_or_else(|| {
                DataFlowError::Invalid("remote peer pull requires Host staging pool".into())
            })?;
            let mut waves: Vec<(Vec<PeerSessionReadItem>, Vec<Vec<Allocation>>)> = Vec::new();
            let mut cur_items: Vec<PeerSessionReadItem> = Vec::new();
            let mut cur_groups: Vec<Vec<Allocation>> = Vec::new();
            let mut cursor = 0usize;
            for item in staged_items {
                let mut remaining = item.page_count;
                let mut cur_page_idx = item.page_idx;
                while remaining > 0 {
                    let space = wave_limit.saturating_sub(cur_groups.len());
                    if space == 0 {
                        waves.push((
                            std::mem::take(&mut cur_items),
                            std::mem::take(&mut cur_groups),
                        ));
                        continue;
                    }
                    let take = remaining.min(space);
                    cur_items.push(PeerSessionReadItem {
                        component: item.component.clone(),
                        rank: item.rank,
                        page_idx: cur_page_idx,
                        page_count: take,
                        expected_bytes: item.expected_bytes,
                    });
                    cur_groups.extend_from_slice(&staged_target_groups[cursor..cursor + take]);
                    cursor += take;
                    cur_page_idx += take;
                    remaining -= take;
                }
            }
            if !cur_items.is_empty() {
                waves.push((cur_items, cur_groups));
            }
            for (wave_items, wave_groups) in waves {
                let sizes: Vec<usize> = wave_groups.iter().map(|dsts| dsts[0].bytes).collect();
                let selector = PeerSessionReadSelector {
                    session_id: target.key.session_id.clone(),
                    parameter: target.key.parameter.clone(),
                    revision: target.key.revision.clone(),
                    domain_key: source_domain_key.to_owned(),
                    epoch,
                    items: wave_items,
                };
                let (descriptor, channel) = client
                    .connect_read(source_endpoint, source_epoch, allow_device, protocol, selector)
                    .await?;
                let mut staging = self
                    .read_remote_into_staging(target, stage_loc, &sizes, descriptor, channel)
                    .await?;
                let mut h2d_pairs: Vec<(Allocation, usize, Allocation, usize, usize)> = Vec::new();
                if let Some((slab, slices)) = staging.packed_spans() {
                    for (dsts, &(offset, bytes)) in wave_groups.iter().zip(slices) {
                        for dst in dsts {
                            h2d_pairs.push((slab.clone(), offset, dst.clone(), 0, dst.bytes.min(bytes)));
                        }
                    }
                } else {
                    for (dsts, stage_alloc) in wave_groups.iter().zip(staging.allocations()) {
                        for dst in dsts {
                            h2d_pairs.push((stage_alloc.clone(), 0, dst.clone(), 0, dst.bytes));
                        }
                    }
                }
                let max_pairs = crate::memory::MAX_COPY_BATCH_PAIRS.max(1);
                staging.arm();
                let mut unknown = false;
                for chunk in h2d_pairs.chunks(max_pairs) {
                    let outcome = self.replicas.copy_allocations_sliced(chunk).await;
                    if matches!(outcome, Completion::Unknown(_)) {
                        unknown = true;
                        let affected: Vec<Allocation> =
                            chunk.iter().map(|(_, _, dst, _, _)| dst.clone()).collect();
                        target.retain_quarantined(affected);
                    }
                    completion_to_result(outcome)?;
                }
                if !unknown {
                    staging.fenced();
                }
            }
        }
        let mut transform_fanout_copies: Vec<(Allocation, Allocation)> = Vec::new();
        for (sources, target_spec, dst_allocs, sibling_allocs) in transform_work {
            let stage_loc = staging_location.as_ref().ok_or_else(|| {
                DataFlowError::Invalid(
                    "heterogeneous remote peer sync requires registered Host staging pool".into(),
                )
            })?;
            let src_specs: Vec<LayoutSpec> = sources.iter().map(|src| src.layout.clone()).collect();
            let bound_plan = self
                .replicas
                .bind_materialization_layout(src_specs, target_spec)
                .await?;
            let wave_pages = (256usize / sources.len().max(1)).max(1);
            let mut page_offset_base = 0usize;
            while page_offset_base < page_count {
                let wave_len = (page_count - page_offset_base).min(wave_pages);
                let mut items = Vec::with_capacity(sources.len());
                let mut sizes = Vec::with_capacity(sources.len() * wave_len);
                for src in &sources {
                    items.push(PeerSessionReadItem {
                        component: src.component.clone(),
                        rank: src.rank,
                        page_idx: start_page + page_offset_base,
                        page_count: wave_len,
                        expected_bytes: src.page_bytes,
                    });
                    for _ in 0..wave_len {
                        sizes.push(src.page_bytes);
                    }
                }
                let selector = PeerSessionReadSelector {
                    session_id: target.key.session_id.clone(),
                    parameter: target.key.parameter.clone(),
                    revision: target.key.revision.clone(),
                    domain_key: source_domain_key.to_owned(),
                    epoch,
                    items,
                };
                let (descriptor, channel) = client
                    .connect_read(source_endpoint, source_epoch, allow_device, protocol, selector)
                    .await?;
                let staging = self
                    .read_remote_into_staging(target, stage_loc, &sizes, descriptor, channel)
                    .await?;
                let dst_slice = &dst_allocs[page_offset_base..page_offset_base + wave_len];
                if let Some((slab, slices)) = staging.packed_spans() {
                    let mut packed_pages = Vec::with_capacity(wave_len);
                    for (rel, dst_alloc) in dst_slice.iter().enumerate() {
                        let mut src_map = BTreeMap::new();
                        for src_idx in 0..sources.len() {
                            let flat_idx = src_idx * wave_len + rel;
                            let (offset, bytes) = slices[flat_idx];
                            src_map.insert(
                                format!("s{src_idx}"),
                                crate::memory::LayoutSpan {
                                    allocation: slab.clone(),
                                    offset,
                                    bytes,
                                },
                            );
                        }
                        let mut dst_map = BTreeMap::new();
                        dst_map.insert(
                            "target".to_owned(),
                            crate::memory::LayoutSpan {
                                allocation: dst_alloc.clone(),
                                offset: 0,
                                bytes: dst_alloc.bytes,
                            },
                        );
                        packed_pages.push(crate::memory::PackedLayoutPage {
                            sources: src_map,
                            targets: dst_map,
                        });
                    }
                    self.replicas
                        .execute_packed_layout_transform_waves(&bound_plan, &packed_pages)
                        .await?;
                } else {
                    let pages = build_layout_pages(
                        wave_len,
                        sources.len(),
                        dst_slice,
                        |rel, src_idx| {
                            let flat_idx = src_idx * wave_len + rel;
                            staging.allocations()[flat_idx].clone()
                        },
                    );
                    self.replicas
                        .execute_layout_transform_waves(&bound_plan, &pages)
                        .await?;
                }
                page_offset_base += wave_len;
            }
            for sibling in sibling_allocs {
                for (src_alloc, dst_alloc) in dst_allocs.iter().zip(sibling) {
                    transform_fanout_copies.push((src_alloc.clone(), dst_alloc));
                }
            }
        }
        if !transform_fanout_copies.is_empty() {
            let max_pairs = crate::memory::MAX_COPY_BATCH_PAIRS.max(1);
            for chunk in transform_fanout_copies.chunks(max_pairs) {
                let outcome = self
                    .transport
                    .clone()
                    .copy_replicas_async(chunk.to_vec())
                    .await;
                if matches!(outcome, Completion::Unknown(_)) {
                    let mut affected = Vec::with_capacity(chunk.len() * 2);
                    for (src, dst) in chunk {
                        affected.push(src.clone());
                        affected.push(dst.clone());
                    }
                    target.retain_quarantined(affected);
                }
                completion_to_result(outcome)?;
            }
        }
        if let Some(started) = pull_started {
            eprintln!(
                "[ttft.v2.peer.pull] waves={} direct_pages={} fanout_copies={} fanout_ms={:.3} total_ms={:.3}",
                direct_wave_count,
                direct_total_pages,
                direct_fanout_count,
                fanout_ms.unwrap_or(0.0),
                started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        Ok(())
    }

    pub(super) async fn serve_peer_session_read(
        self: &Arc<Self>,
        request: PeerSessionReadRequest,
        channel: TcpStream,
    ) -> Result<RemoteDescriptor> {
        self.transfers
            .validate_remote_protocol(request.transfer_protocol)?;
        let selector = &request.peer_read;
        let key = PeerSessionKey {
            session_id: selector.session_id.clone(),
            parameter: selector.parameter.clone(),
            revision: selector.revision.clone(),
            domain_key: selector.domain_key.clone(),
        };
        let record = self
            .peer_sessions
            .get(&key)
            .ok_or_else(|| DataFlowError::Stale("peer session source no longer active".into()))?;
        let outgoing_guard = record.begin_outgoing_io()?;
        let allocations = {
            let guard = record.mutable.lock();
            match &guard.status {
                crate::global_param::peer_session::PeerSessionStatus::Active => {}
                crate::global_param::peer_session::PeerSessionStatus::Closing => {
                    return Err(DataFlowError::Cancelled);
                }
                crate::global_param::peer_session::PeerSessionStatus::Broken(reason) => {
                    return Err(DataFlowError::Transfer(format!(
                        "peer session source broken: {reason}"
                    )));
                }
            }
            let total_pages = selector.total_pages()?;
            let mut selected = Vec::with_capacity(total_pages);
            for item in &selector.items {
                let component = guard
                    .components
                    .iter()
                    .find(|comp| comp.component == item.component && comp.rank.rank == item.rank)
                    .ok_or_else(|| {
                        DataFlowError::Stale(format!(
                            "peer session component {} rank {} absent",
                            item.component, item.rank
                        ))
                    })?;
                let end_idx = item.page_idx + item.page_count;
                let slice = component.allocations.get(item.page_idx..end_idx).ok_or_else(|| {
                    DataFlowError::Stale(format!(
                        "peer session page range {}..{} out of bounds",
                        item.page_idx, end_idx
                    ))
                })?;
                for alloc in slice {
                    if alloc.bytes != item.expected_bytes {
                        return Err(DataFlowError::Stale(
                            "peer session source allocation byte size mismatch".into(),
                        ));
                    }
                    selected.push(alloc.clone());
                }
            }
            selected
        };
        let stage_loc = self.remote_staging_location()?;
        let (mut source, mut staging_holder) = self
            .replicas
            .prepare_allocation_remote_source(
                &allocations,
                request.allow_device,
                stage_loc.as_ref(),
            )
            .await?;
        if self.stopping() {
            return Err(DataFlowError::Stopping);
        }
        let descriptor = source.export(channel)?;
        if let Some(staging) = &mut staging_holder {
            staging.arm();
        }
        let runtime = self.clone();
        let session_key = key.clone();
        omni_native_runtime::task::Task::try_spawn_background(async move {
            let outgoing_guard = outgoing_guard;
            let mut staging_holder = staging_holder;
            let outcome = source.drain_async().await;
            match outcome {
                ProducerOutcome::Complete | ProducerOutcome::Cancelled => {
                    if let Some(staging) = &mut staging_holder {
                        staging.fenced();
                    }
                    drop(outgoing_guard);
                }
                ProducerOutcome::Unknown(reason) => {
                    if staging_holder.is_none() {
                        record.retain_quarantined(allocations);
                    }
                    // Release our outgoing IO guard BEFORE calling teardown_peer_session_key;
                    // otherwise wait_io_drained_timeout inside teardown deadlocks on this task's own guard.
                    drop(outgoing_guard);
                    let _ = runtime
                        .teardown_peer_session_key(
                            &session_key,
                            Some(format!("remote peer read completion unknown: {reason}")),
                            true,
                        )
                        .await;
                }
            }
        })
        .map_err(|_| DataFlowError::Stopping)?;
        Ok(descriptor)
    }

    pub(super) async fn release_peer_session_by_selector(
        self: &Arc<Self>,
        session_id: &str,
        parameter: &str,
        revision: &str,
        domain_key: &str,
        cancel: bool,
        reason: &str,
        notify_peers: bool,
        expected_incarnation: Option<u64>,
    ) -> Result<usize> {
        let records = self.peer_sessions.find_by_session(
            session_id,
            parameter,
            revision,
            (!domain_key.is_empty()).then_some(domain_key),
        );
        let mut count = 0usize;
        let broken_reason = if cancel && !reason.is_empty() {
            Some(reason.to_owned())
        } else {
            None
        };
        for record in records {
            if let Some(expected) = expected_incarnation {
                if record.incarnation != expected {
                    continue;
                }
            }
            if self
                .teardown_peer_session_key(&record.key, broken_reason.clone(), notify_peers)
                .await?
            {
                count += 1;
            }
        }
        Ok(count)
    }

    pub(super) async fn teardown_peer_session_key(
        self: &Arc<Self>,
        key: &PeerSessionKey,
        broken_reason: Option<String>,
        notify_peers: bool,
    ) -> Result<bool> {
        let Some(record) = self.peer_sessions.remove(key) else {
            return Ok(false);
        };
        let (_, peers) = record.mark_closing_or_broken(broken_reason.clone());
        // Drop any queued-but-unstarted async pulls immediately so their IO guards
        // do not delay wait_io_drained_timeout during teardown.
        {
            let pending = {
                let mut q = record.async_pull_queue.lock();
                std::mem::take(&mut q.pending)
            };
            drop(pending);
        }
        let reason_text = broken_reason.unwrap_or_else(|| "peer_session_closed".into());
        if notify_peers && !peers.is_empty() {
            self.fanout_peer_release(key, &peers, true, &reason_text).await;
        }
        let io_drained = record
            .wait_io_drained_timeout(crate::global_param::limits::PEER_REMOTE_READ_TIMEOUT)
            .await
            .is_ok();
        let allocations = record.take_all_allocations();
        self.replicas
            .retain_quarantined_allocations(record.take_quarantined_allocations());
        if !allocations.is_empty() {
            if !io_drained {
                // Unconfirmed in-flight IO timed out: retain allocations in quarantine
                // rather than freeing potentially active RDMA buffers or hanging forever.
                self.replicas.retain_quarantined_allocations(allocations);
                return Err(DataFlowError::Quarantined(format!(
                    "peer session {} teardown timed out waiting for in-flight IO; allocations quarantined",
                    key.session_id
                )));
            }
            let mut retries = 0usize;
            loop {
                match self.transport.free_group(&allocations) {
                    Ok(()) => break,
                    Err(DataFlowError::Busy(_)) if retries < 20 => {
                        retries += 1;
                        let _ = omni_native_runtime::io::sleep(Duration::from_millis(5)).await;
                    }
                    Err(DataFlowError::Busy(_)) => {
                        self.replicas.defer_busy_allocations(allocations);
                        break;
                    }
                    Err(error) => {
                        self.replicas.retain_quarantined_allocations(allocations);
                        return Err(error);
                    }
                }
            }
        }
        Ok(true)
    }

    async fn fanout_peer_release(
        self: &Arc<Self>,
        source_key: &PeerSessionKey,
        peers: &[PeerParticipant],
        cancel: bool,
        reason: &str,
    ) {
        if peers.is_empty() {
            return;
        }
        let concurrency = std::num::NonZeroUsize::new(peers.len().min(16)).unwrap();
        let tasks = peers.iter().cloned().map(|peer| {
            let runtime = self.clone();
            let source_key = source_key.clone();
            let reason = reason.to_owned();
            async move {
            let peer_parameter = peer
                .parameter
                .as_deref()
                .unwrap_or(source_key.parameter.as_str());
            let peer_revision = peer
                .revision
                .as_deref()
                .unwrap_or(source_key.revision.as_str());
                if peer.endpoint == runtime.config.endpoint {
                    if peer.domain_key.is_empty() || peer.domain_key == source_key.domain_key {
                        return;
                    }
                    let target_key = PeerSessionKey {
                        session_id: source_key.session_id.clone(),
                        parameter: peer_parameter.to_owned(),
                        revision: peer_revision.to_owned(),
                        domain_key: peer.domain_key.clone(),
                    };
                    let _ = Box::pin(runtime.teardown_peer_session_key(
                        &target_key,
                        Some(reason),
                        false,
                    ))
                    .await;
                } else if let Some(client) = &runtime.peer_session_client {
                    let action = PeerSessionControlAction::ReleaseSession {
                        session_id: source_key.session_id.clone(),
                        parameter: peer_parameter.to_owned(),
                        revision: peer_revision.to_owned(),
                        domain_key: peer.domain_key.clone(),
                        cancel,
                        reason,
                    };
                    let _ = client
                        .control(
                            &peer.endpoint,
                            0,
                            action,
                            Some(Duration::from_millis(1500)),
                        )
                        .await;
                }
            }
        });
        let _ = omni_native_runtime::task::collect_bounded(tasks, concurrency).await;
    }

    pub(super) fn on_owner_closed_peer_sessions(self: &Arc<Self>, owner: OwnerToken) {
        self.peer_sessions.release_owner_handoffs(owner);
        let keys = self.peer_sessions.take_owner_sessions(owner);
        if keys.is_empty() {
            return;
        }
        let runtime = self.clone();
        let _ = omni_native_runtime::task::Task::try_spawn_background(async move {
            let concurrency = std::num::NonZeroUsize::new(keys.len().min(16)).unwrap();
            let reason = format!("local owner {} disconnected", owner.id);
            let tasks = keys.into_iter().map(|key| {
                let runtime = runtime.clone();
                let reason = reason.clone();
                async move {
                    let _ = runtime
                        .teardown_peer_session_key(&key, Some(reason), true)
                        .await;
                }
            });
            let _ = omni_native_runtime::task::collect_bounded(tasks, concurrency).await;
        });
    }

    pub(super) async fn sweep_peer_sessions_once(self: &Arc<Self>) {
        let _ = self.replicas.reap_publications().await;
        let now = Instant::now();
        let expired = self.peer_sessions.expired_keys(now);
        if !expired.is_empty() {
            let concurrency = std::num::NonZeroUsize::new(expired.len().min(16)).unwrap();
            let tasks = expired.into_iter().map(|key| {
                let runtime = self.clone();
                async move {
                    let _ = runtime
                        .teardown_peer_session_key(
                            &key,
                            Some("peer session idle ttl expired".into()),
                            true,
                        )
                        .await;
                }
            });
            let _ = omni_native_runtime::task::collect_bounded(tasks, concurrency).await;
        }
        let _ = self.replicas.reap_publications().await;
        let Some(client) = &self.peer_session_client else {
            return;
        };
        let records = self.peer_sessions.all_records();
        let mut remote_peers: BTreeMap<String, u64> = BTreeMap::new();
        for record in &records {
            let guard = record.mutable.lock();
            for peer in &guard.peers {
                if peer.endpoint != self.config.endpoint {
                    let entry = remote_peers
                        .entry(peer.endpoint.clone())
                        .or_insert(peer.peer_epoch);
                    if *entry == 0 && peer.peer_epoch != 0 {
                        *entry = peer.peer_epoch;
                    } else if peer.peer_epoch != 0 {
                        *entry = (*entry).max(peer.peer_epoch);
                    }
                }
            }
        }
        let mut dead_or_restarted: Vec<(String, Option<u64>, String)> = Vec::new();
        if !remote_peers.is_empty() {
            let concurrency = std::num::NonZeroUsize::new(
                remote_peers
                    .len()
                    .min(crate::global_param::limits::PEER_SESSION_PING_CONCURRENCY),
            )
            .unwrap();
            let probes = remote_peers.into_iter().map(|(endpoint, expected_epoch)| {
                let client = client.clone();
                async move {
                    let probe = client
                        .control(
                            &endpoint,
                            0,
                            PeerSessionControlAction::Ping,
                            Some(Duration::from_millis(1500)),
                        )
                        .await;
                    (endpoint, expected_epoch, probe)
                }
            });
            for (endpoint, expected_epoch, probe) in
                omni_native_runtime::task::collect_bounded(probes, concurrency).await
            {
                match probe {
                    Ok(reply) => {
                        if expected_epoch != 0 && reply.epoch != expected_epoch {
                            dead_or_restarted.push((
                                endpoint,
                                Some(reply.epoch),
                                format!(
                                    "peer MM restarted with epoch {} (expected {expected_epoch})",
                                    reply.epoch
                                ),
                            ));
                        }
                    }
                    Err(error) => {
                        dead_or_restarted.push((
                            endpoint,
                            None,
                            format!("peer MM unreachable: {error}"),
                        ));
                    }
                }
            }
        }
        let mut to_close: BTreeSet<PeerSessionKey> = BTreeSet::new();
        let mut reasons: BTreeMap<PeerSessionKey, String> = BTreeMap::new();
        for (endpoint, observed_epoch, reason) in dead_or_restarted {
            for key in self
                .peer_sessions
                .sessions_for_remote_endpoint(&endpoint, observed_epoch)
            {
                to_close.insert(key.clone());
                reasons.entry(key).or_insert_with(|| reason.clone());
            }
        }
        if !to_close.is_empty() {
            let concurrency = std::num::NonZeroUsize::new(to_close.len().min(16)).unwrap();
            let tasks = to_close.into_iter().map(|key| {
                let runtime = self.clone();
                let reason = reasons
                    .remove(&key)
                    .unwrap_or_else(|| "peer MM disconnected".into());
                async move {
                    let _ = runtime
                        .teardown_peer_session_key(&key, Some(reason), true)
                        .await;
                }
            });
            let _ = omni_native_runtime::task::collect_bounded(tasks, concurrency).await;
        }
    }

    pub(super) async fn teardown_peer_sessions_for_locations(
        self: &Arc<Self>,
        locations: &[Location],
        reason: &str,
    ) -> Result<usize> {
        let keys = self.peer_sessions.sessions_using_locations(locations);
        let mut count = 0usize;
        let mut first_error = None;
        for key in keys {
            match self
                .teardown_peer_session_key(&key, Some(reason.to_owned()), true)
                .await
            {
                Ok(true) => count += 1,
                Ok(false) => {}
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(count)
    }

    pub(super) async fn shutdown_all_peer_sessions(self: &Arc<Self>) -> Result<()> {
        let records = self.peer_sessions.all_records();
        let mut first_error = None;
        for record in records {
            if let Err(error) = self
                .teardown_peer_session_key(
                    &record.key,
                    Some("local MM shutting down".into()),
                    true,
                )
                .await
            {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        let _ = self.replicas.reap_publications().await;
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}
