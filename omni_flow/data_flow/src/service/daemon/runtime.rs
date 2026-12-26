use super::{config::{ServiceConfig, PoolStorage, TransportConfig}, protocol::ServiceRequest};
use crate::{transport::Transport, transfer_engine::{NativeEngine, transport::MooncakeTransport}};
use crate::{types::{DataFlowError, Result, TransferKind},
    global_param::{local_transport::LocalTransport, metadata::redis::RedisMetadata,
        replicas::{Location, StorageMedium, PageIdentity, ReplicaKey}}};
use crate::global_param::{replicas::ReplicaStore, transfers::{PhysicalTransfers,TransferPlan}};
use parking_lot::Mutex;
use omni_native_runtime::io::AsyncRwLock;
use serde_json::{json, Value};
use std::{collections::HashMap, sync::{Arc, atomic::{AtomicBool, Ordering}},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH}};
#[path="preload.rs"] mod preload;
#[path="registration_runtime.rs"] mod registration_runtime;
#[path="model_workspace.rs"] mod model_workspace;
#[path="management_runtime.rs"] mod management_runtime;
#[path="request_runtime.rs"] mod request_runtime;
#[path="checkpoint_materialization.rs"] mod checkpoint_materialization;
#[path="checkpoint_preparation.rs"] mod checkpoint_preparation;
#[path="resource_prepare.rs"] mod resource_prepare;
#[path="resource_prepare_runtime.rs"] mod resource_prepare_runtime;
#[path="resource_prepare_context.rs"] mod resource_prepare_context;
#[path="resource_prepare_geometry.rs"] mod resource_prepare_geometry;
#[path="resource_prepare_activation.rs"] mod resource_prepare_activation;
#[path="peer_session_runtime.rs"] mod peer_session_runtime;
pub use peer_session_runtime::PeerSessionRequest;

async fn register_resource_layouts(metadata:&RedisMetadata,identity:&PageIdentity,resource:&super::config::ResourceConfig)->Result<()> {
    let mut specs=std::collections::BTreeMap::new();
    let mut insert=|layout:&str,components:&std::collections::BTreeMap<String,crate::core::layout::LayoutSpec>|->Result<()> {
        for (component,spec) in components {
            if let Some(old)=specs.insert((layout.to_string(),component.clone()),spec.clone()) {
                if old!=*spec {return Err(DataFlowError::Invalid("conflicting resource layout descriptions".into()));}
            }
        }Ok(())
    };
    insert(&resource.layout,&resource.component_layouts)?;
    if let Some(coverage)=&resource.layout_coverage {
        insert(&coverage.canonical_layout_id()?,&coverage.declarations[0].canonical_component_layouts)?;
        for declaration in &coverage.declarations {insert(&declaration.layout,&declaration.component_layouts)?;}
    }
    metadata.register_typed_layouts(identity,&specs).await
}

struct HeartbeatState { healthy: bool, last_success: Instant, failures: u64, last_failure:Option<String> }
struct Heartbeat { state: Mutex<HeartbeatState> }
pub struct ServiceRuntime {
    observer:Arc<super::observability::Observer>,
    pub config: ServiceConfig,
    replicas: Arc<ReplicaStore>, transfers: Arc<PhysicalTransfers>, epoch: u64,
    registry:Arc<super::registry::Registry>,
    copy_client:Option<super::remote::RequestCopyClient>,
    peer_session_client:Option<Arc<super::remote::PeerSessionRemoteClient>>,
    peer_allowlist:Option<Arc<super::remote::PeerAllowlist>>,
    peer_sessions:Arc<crate::global_param::peer_session::PeerSessionRegistry>,
    peer_sweeper:Mutex<Option<super::cleanup::Background>>,
    self_weak:Mutex<Option<std::sync::Weak<ServiceRuntime>>>,
    workspaces:Arc<model_workspace::Workspaces>,
    capacity:super::capacity::CapacityQuorums,
    tiers:Mutex<Option<Arc<crate::global_param::transfers::TierMaintenance>>>,tier_report:Mutex<Value>,
    transport: Arc<dyn Transport>,
    metadata:Arc<RedisMetadata>,
    materializer:Option<Arc<dyn crate::global_param::transfers::SequenceMaterializer>>,
    tmp: Arc<crate::tmp_param::TmpParams>,
    weights: Arc<crate::weight_share::WeightShare>,
    global_refs: Arc<crate::global_param::request_refs::GlobalRequestRefs>,
    heartbeat: Arc<Heartbeat>, heartbeat_task:super::cleanup::Background,
    cleanup: super::cleanup::CleanupWorker,
    external_kv_gc_task: Option<super::cleanup::Background>,
    external_kv_gc_report: Arc<Mutex<Value>>,
    tmp_demotion_task: Option<super::cleanup::Background>,
    admission: AsyncRwLock<()>, stopping: AtomicBool, foreground_quiet_until:Mutex<Instant>}
impl ServiceRuntime {
    fn register_macro_metadata_from_manifest(&self, manifest: &super::models::ModelManifest) {
        for component in &manifest.components {
            let template = PageIdentity {
                parameter: manifest.resource.parameter.clone().into(),
                revision: manifest.resource.revision.clone().into(),
                schema: manifest.resource.schema.clone().into(),
                component: component.component.clone().into(),
                page_id: 0,
            };
            let page_tokens = if super::models::is_token_page_group(&component.resource_group) {
                usize::try_from(component.layout.tensor.page_size).unwrap_or(0)
            } else {
                0
            };
            self.replicas.register_component_page_tokens(&template, page_tokens);
            if let Ok(target) = self.registered_replica(&component.pool, &manifest.resource.layout) {
                self.replicas
                    .register_target_page_stripe(&target, component.effective_page_stripe());
                self.replicas.register_primary_l1_location(&target.location);
                if let Some(strategy) = &manifest.parallel_strategy {
                    let domain_key = match component.resource_group.kind {
                        super::models::ResourceGroupKind::TokenPages => Some("full_attention"),
                        super::models::ResourceGroupKind::WindowPages => Some("sliding_window"),
                        super::models::ResourceGroupKind::StateSlots => Some("linear_state"),
                        _ => None,
                    };
                    if let Some(domain) = domain_key.and_then(|key| strategy.component_domains.get(key)) {
                        self.replicas.register_target_publish_owner(&target, domain.publish_owner);
                        self.replicas.register_target_token_shard(&target, domain.token_shard.clone());
                    } else if matches!(
                        component.resource_group.kind,
                        super::models::ResourceGroupKind::TokenPages
                    ) && strategy.attn_dcp_size > 1
                    {
                        self.replicas.register_target_token_shard(
                            &target,
                            super::models::ComponentTokenShard::Cyclic {
                                stride: strategy.attn_dcp_size,
                                first: strategy.attn_dcp_rank,
                                interleave_size: 1,
                            },
                        );
                    }
                }
            }
        }
    }
    fn register_layout_merge_if_complete(&self,manifest:&super::models::ModelManifest)->Result<()> {
        let coverage=manifest.resource.layout_coverage.as_ref().ok_or_else(||DataFlowError::Invalid("model TP coverage".into()))?;
        let mut models=self.registry.registration_members(&manifest.resource.parameter,&manifest.resource.revision)
            .into_iter().filter(|model|model.resource.schema==manifest.resource.schema
                && model.resource.layout_coverage.as_ref()==Some(coverage)
                && model.slot_domain==manifest.slot_domain
                && model.data_parallel_rank==manifest.data_parallel_rank
                && model.replica==manifest.replica && model.pipeline==manifest.pipeline).collect::<Vec<_>>();
        if models.is_empty() {return Ok(());}
        models.sort_by_key(|model|model.rank);
        let mut seen_local_ranks = std::collections::HashSet::with_capacity(models.len());
        for model in &models {
            let local_rank = model.local_rank().map_err(|_| DataFlowError::Invalid("TP merge rank manifests are ambiguous".into()))?;
            if !seen_local_ranks.insert(local_rank) {
                return Err(DataFlowError::Invalid("TP merge rank manifests are ambiguous".into()));
            }
        }
        if models.len() == coverage.declarations.len()
            && models.iter().enumerate().any(|(rank, model)| model.local_rank().ok() != Some(rank as u32))
        {
            return Err(DataFlowError::Invalid("TP merge rank manifests are ambiguous".into()));
        }
        let Some(tier)=models[0].cold_tiers.first() else {return Ok(());};
        let canonical=coverage.canonical_layout_id()?;
        let targets=tier.targets.iter().map(|(component,pool)|Ok((component.clone(),self.registered_replica(pool,&canonical)?)))
            .collect::<Result<Vec<_>>>()?;
        let canonical_components = &coverage.declarations[0].canonical_component_layouts;
        let mut stripe_groups: std::collections::BTreeMap<super::models::PageStripe, Vec<Vec<(String, ReplicaKey)>>> =
            std::collections::BTreeMap::new();
        for model in &models {
            let mut components = model
                .components
                .iter()
                .filter(|component| super::models::is_token_page_group(&component.resource_group))
                .collect::<Vec<_>>();
            components.sort_by_key(|component| &component.component);
            if components.is_empty() {
                continue;
            }
            let stripe = components[0].effective_page_stripe();
            if components.iter().any(|c| c.effective_page_stripe() != stripe) {
                return Err(DataFlowError::Invalid(
                    "token-page components within one rank disagree on page_stripe".into(),
                ));
            }
            let group = components
                .into_iter()
                .map(|component| {
                    Ok((
                        component.component.clone(),
                        self.registered_replica(&component.pool, &model.resource.layout)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            stripe_groups.entry(stripe).or_default().push(group);
        }
        let template=super::registry::identity(&models[0].resource);
        let target_map: std::collections::HashMap<&str, &ReplicaKey> = targets
            .iter()
            .map(|(component, key)| (component.as_str(), key))
            .collect();
        let mut downstream=Vec::new();
        let mut merge_policies = Vec::new();
        for sources in stripe_groups.into_values() {
            let candidate_groups = partition_stripe_replica_groups(&self.replicas, sources);
            for replica_sources in candidate_groups {
                // Verify this local replica group covers every canonical
                // token-page component before registering its offload route
                // (so multi-node partial Head-TP waits until all shards arrive
                // while node-local complete KVP/MLA replicas activate cleanly).
                let replica_complete = if models.len() == coverage.declarations.len()
                    && replica_sources.len() == models.len()
                {
                    true
                } else {
                    targets.iter().all(|(comp, _)| {
                        let Some(canon_spec) = canonical_components.get(comp) else {
                            return false;
                        };
                        let mut shard_specs = Vec::new();
                        for (idx, group) in replica_sources.iter().enumerate() {
                            if let Some((_, src_key)) = group.iter().find(|(c, _)| c == comp) {
                                if let Ok(spec) = self.replicas.component_layout(&src_key.layout, comp) {
                                    if &spec == canon_spec {
                                        return true;
                                    }
                                    let digest = spec
                                        .compile(super::models::layout_limits())
                                        .ok()
                                        .map(|c| format!("{:x?}", c.semantic_digest()));
                                    shard_specs.push(crate::core::layout::ShardSpec {
                                        id: format!("s{idx}"),
                                        peer: None,
                                        replica_group: digest,
                                        layout: spec,
                                    });
                                }
                            }
                        }
                        !shard_specs.is_empty()
                            && crate::core::layout::ReshardPlan::build(
                                shard_specs,
                                vec![crate::core::layout::ShardSpec {
                                    id: "canonical".into(),
                                    peer: None,
                                    replica_group: None,
                                    layout: canon_spec.clone(),
                                }],
                                super::models::layout_limits(),
                            )
                            .is_ok()
                    })
                };
                if !replica_complete {
                    // Multi-node Head-TP (e.g. 2-node TP=16 where each node owns a strict
                    // subset of canonical heads): if cold tier pools match the rank's own
                    // layout (direct per-rank tiering without cross-node merge), still
                    // activate GPU/NPU -> Host/SSD offload routes for every local rank.
                    for rank_group in replica_sources {
                        let direct_ok = rank_group.iter().all(|(comp, src_key)| {
                            let aligned_ok = self
                                .replicas
                                .aligned_locations(&src_key.location)
                                .ok()
                                .map_or(true, |locs| locs.is_empty() || locs.len() == rank_group.len());
                            tier.targets.get(comp.as_str()).is_some_and(|pool| {
                                aligned_ok
                                    && self.registered_replica(pool, &src_key.layout).is_ok()
                                    && self.replicas.pool_usage(&src_key.location).ok().map(|u| u.page_bytes)
                                        == self
                                            .registered_replica(pool, &src_key.layout)
                                            .ok()
                                            .and_then(|dst| self.replicas.pool_usage(&dst.location).ok())
                                            .map(|u| u.page_bytes)
                            })
                        });
                        if direct_ok {
                            for (comp, src_key) in rank_group {
                                if let Some(pool) = tier.targets.get(comp.as_str()) {
                                    if let Ok(dst_key) = self.registered_replica(pool, &src_key.layout) {
                                        downstream.push(crate::global_param::transfers::TierPolicy {
                                            watermark_enabled: tier.watermark_enabled,
                                            source: src_key,
                                            target: dst_key,
                                            high_percent: tier.high_percent,
                                            low_percent: tier.low_percent,
                                            batch_pages: tier.batch_pages,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                // A single-source replica whose per-component layout already matches
                // the canonical target layout needs no TP reshard merge. Emit
                // ordinary `TierPolicy` routes so aligned GPU->Host offload uses
                // multi-page batched `TierGroup` waves instead of single-page merges,
                // provided its physical aligned slot group covers exactly these
                // source pools (never a multi-rank shared aligned group).
                let can_use_direct_tier = replica_sources.len() == 1
                    && replica_sources[0].len() == targets.len()
                    && replica_sources[0].iter().all(|(comp, src_key)| {
                        let aligned_ok = self
                            .replicas
                            .aligned_locations(&src_key.location)
                            .ok()
                            .map_or(true, |locs| locs.is_empty() || locs.len() == replica_sources[0].len());
                        target_map.get(comp.as_str()).is_some_and(|dst_key| {
                            aligned_ok
                                && src_key.layout == dst_key.layout
                                && self.replicas.pool_usage(&src_key.location).ok().map(|u| u.page_bytes)
                                    == self.replicas.pool_usage(&dst_key.location).ok().map(|u| u.page_bytes)
                        })
                    });
                if can_use_direct_tier {
                    for (comp, src_key) in replica_sources.into_iter().next().unwrap() {
                        let dst_key = (*target_map[comp.as_str()]).clone();
                        downstream.push(crate::global_param::transfers::TierPolicy {
                            watermark_enabled: tier.watermark_enabled,
                            source: src_key,
                            target: dst_key,
                            high_percent: tier.high_percent,
                            low_percent: tier.low_percent,
                            batch_pages: tier.batch_pages,
                        });
                    }
                } else {
                    merge_policies.push(crate::global_param::transfers::LayoutMergePolicy {
                        watermark_enabled: tier.watermark_enabled,
                        template: template.clone(),
                        sources: replica_sources,
                        targets: targets.clone(),
                        high_percent: tier.high_percent,
                        low_percent: tier.low_percent,
                        batch_pages: tier.batch_pages,
                    });
                }
            }
        }
        if downstream.is_empty() && merge_policies.is_empty() {
            return Ok(());
        }
        // After the TP merge, every tier carries the canonical layout. Reuse
        // ordinary global-param tiering rather than another TP transfer path.
        let mut source_tier=tier;
        for target_tier in models[0].cold_tiers.iter().skip(1) {
            for (component,target) in &target_tier.targets {
                downstream.push(crate::global_param::transfers::TierPolicy {watermark_enabled:target_tier.watermark_enabled,
                    source:self.registered_replica(&source_tier.targets[component],&canonical)?,
                    target:self.registered_replica(target,&canonical)?,
                    high_percent:target_tier.high_percent,low_percent:target_tier.low_percent,
                    batch_pages:target_tier.batch_pages});
            }
            source_tier=target_tier;
        }
        let mut tiers=self.tiers.lock();
        if tiers.is_none() {
            let created = Arc::new(crate::global_param::transfers::TierMaintenance::new(vec![])?);
            let timeout_ms = self.config.tiering.as_ref().and_then(|t| t.offload_timeout_ms).unwrap_or(self.config.offload_timeout_ms);
            created.set_offload_timeout_ms(timeout_ms)?;
            *tiers = Some(created);
            self.transfers.bind_tier_maintenance(tiers.as_ref().unwrap());
        }
        tiers.as_ref().unwrap().add_policy_batch(downstream, merge_policies)
    }
    pub(super) fn observe_rpc(&self,frame:&[u8])->Option<super::observability::DispatchSpan> {self.observer.dispatch(frame)}
    pub(super) fn maintenance_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.transport.capacity_events()}
    pub(super) fn maintenance(&self) {
        if self.stopping() || !self.healthy() {return;}
        let started=Instant::now();
        let config=self.config.tiering.clone().unwrap_or(super::tiering::TieringConfig {interval_ms:100,routes:vec![],offload_timeout_ms:None});
        let result=(|| {
            let Some(mut tiers)=self.tiers.try_lock() else {return Ok(json!({"state":"busy"}));};
            if tiers.is_none() {
                let policies=config.routes.iter().map(|route| {
                    let resource=self.registry.resource(&route.resource)?;
                    Ok(crate::global_param::transfers::TierPolicy {watermark_enabled:route.watermark_enabled,source:self.registered_replica(&route.source,&resource.layout)?,target:self.registered_replica(&route.target,&resource.layout)?,
                        high_percent:route.high_percent,low_percent:route.low_percent,batch_pages:route.batch_pages})
                }).collect::<Result<Vec<_>>>()?;
                let created = Arc::new(crate::global_param::transfers::TierMaintenance::new(policies)?);
                let timeout_ms = config.offload_timeout_ms.unwrap_or(self.config.offload_timeout_ms);
                created.set_offload_timeout_ms(timeout_ms)?;
                *tiers = Some(created);
                self.transfers.bind_tier_maintenance(tiers.as_ref().unwrap());
            }
            let foreground=self.global_refs.held_references()>0 || Instant::now()<*self.foreground_quiet_until.lock();
            let tick=tiers.as_ref().unwrap().tick_with_foreground(&self.transfers,foreground)?;
            Ok(json!({"state":"active","tick":tick}))
        })();
        let elapsed_us=started.elapsed().as_micros() as u64;
        let mut report=self.tier_report.lock();
        let ticks=report["ticks"].as_u64().unwrap_or(0)+1;
        let queued_total=report["queued_total"].as_u64().unwrap_or(0);
        let deferred_total=report["deferred_foreground_total"].as_u64().unwrap_or(0);
        let retired_total=report["retired_total"].as_u64().unwrap_or(0);
        let quarantined_total=report["quarantined_total"].as_u64().unwrap_or(0);
        let max_elapsed_us=report["max_elapsed_us"].as_u64().unwrap_or(0).max(elapsed_us);
        let mut next=match result {
            Ok(value)=>value,Err(DataFlowError::NotFound(_))=>json!({"state":"waiting_registered_pools"}),
            Err(error)=>json!({"state":"error","message":error.to_string()})};
        let queued=next["tick"]["queued"].as_u64().unwrap_or(0);
        let deferred=next["tick"]["deferred_foreground"].as_u64().unwrap_or(0);
        next["ticks"]=json!(ticks);
        next["queued_total"]=json!(queued_total+queued);
        next["deferred_foreground_total"]=json!(deferred_total+deferred);
        next["retired_total"]=json!(retired_total+next["tick"]["retired"].as_u64().unwrap_or(0));
        next["quarantined_total"]=json!(quarantined_total+next["tick"]["quarantined"].as_u64().unwrap_or(0));
        next["last_elapsed_us"]=json!(elapsed_us);
        next["max_elapsed_us"]=json!(max_elapsed_us);
        if (queued>0 || (deferred>0 && ticks%10==0)) && std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1")) {
            eprintln!("[ttft.v2.watermark.tick] queued={} pending={} deferred_foreground={} elapsed_ms={:.3}",queued,
                next["tick"]["pending"].as_u64().unwrap_or(0),deferred,elapsed_us as f64/1000.0);
        }
        *report=next;
    }
    pub(super) fn start_remote(self:&Arc<Self>)->Result<Option<super::remote::RemoteServer>> {
        self.bind_self_runtime();
        let Some(config)=self.config.remote.clone() else {return Ok(None);};
        let allowlist=self.peer_allowlist.clone().unwrap_or_else(||super::remote::PeerAllowlist::from_static(&config.allowed_peers));
        let weak=Arc::downgrade(self);
        let preload_runtime=Arc::downgrade(self);
        let retirement_runtime=Arc::downgrade(self);
        let copy_runtime=Arc::downgrade(self);
        let peer_control_runtime=Arc::downgrade(self);
        let peer_read_runtime=Arc::downgrade(self);
        let session_metadata=self.metadata.clone();
        super::remote::RemoteServer::start_with_peer_session_handlers_and_allowlist(config,allowlist,self.config.endpoint.clone(),self.epoch,Arc::new(move|request,channel| {
            let runtime=weak.upgrade();
            Box::pin(async move {let runtime=runtime.ok_or(DataFlowError::Stopping)?;
            let _admission=runtime.admission.read().await;
            if runtime.stopping() {return Err(DataFlowError::Stopping);}
            if !runtime.healthy() {return Err(DataFlowError::Metadata("remote provider heartbeat is unconfirmed".into()));}
            if let Some(frozen)=&request.frozen {
                // Authenticate the physical rows against the original live job
                // before resolving model identity; metadata alone is no grant.
                runtime.transfers.validate_frozen_remote_source(frozen.owner,frozen.request,frozen.operation,&frozen.ranges,request.allow_device)?;
                let components=frozen.components.as_ref().filter(|values|values.len()==frozen.ranges.len())
                    .ok_or_else(||DataFlowError::Invalid("native frozen source registration coverage absent".into()))?;
                for (row,expected) in frozen.ranges.iter().zip(components) {
                    let binding=super::transfers::FrozenComponentBinding {resource:expected.resource.clone(),component:expected.component.clone()};
                    if runtime.registry.frozen_component(&binding,row)?!=*expected {
                        return Err(DataFlowError::Stale("frozen source registration differs from original allocation".into()));
                    }
                }
            }
            if let Some(selectors)=&request.typed {
                runtime.transfers.validate_remote_protocol(request.transfer_protocol)?;
                runtime.transfers.serve_tensor_source_route(selectors.clone(),runtime.tmp.clone(),runtime.weights.clone(),channel,runtime.tensor_staging_arena()?,request.allow_device).await
            }else{
                let staging=runtime.config.remote.as_ref().and_then(|remote|remote.staging_pool.as_ref())
                    .map(|name|runtime.registry.pool(name).map(|pool|runtime.registry.location(&pool.config))).transpose()?;
                let device_staging=runtime.registry.device_tmp_pools();
                super::remote::serve_with_device_staging(&runtime.transfers,runtime.metadata.clone(),&request,channel,staging,device_staging).await
            }})
        }),Some(Arc::new(move|request,channel,permit| {
            let runtime=preload_runtime.upgrade();
            Box::pin(async move {runtime.ok_or(DataFlowError::Stopping)?.serve_preload(&request,channel,permit).await})
        })),Some(Arc::new(move|owner,request| {
            let runtime=retirement_runtime.upgrade().ok_or(DataFlowError::Stopping)?;
            Ok(runtime.transfers.request_retired(owner,request))
        })),Some(Arc::new(move|request|session_metadata.session_document(request))),Some(Arc::new(move|request| {
            let runtime=copy_runtime.upgrade();
            Box::pin(async move {
                let runtime=runtime.ok_or(DataFlowError::Stopping)?;
                let _admission=runtime.admission.read().await;
                if runtime.stopping() {return Err(DataFlowError::Stopping);}
                runtime.authorized_request_copy(request).await
            })
        })),Some(Arc::new(move|action| {
            let runtime=peer_control_runtime.upgrade();
            Box::pin(async move {
                let runtime=runtime.ok_or(DataFlowError::Stopping)?;
                let _admission=runtime.admission.read().await;
                if runtime.stopping() && !matches!(action,super::remote::PeerSessionControlAction::ReleaseSession {..}) {
                    return Err(DataFlowError::Stopping);
                }
                runtime.handle_peer_control_action(action).await
            })
        })),Some(Arc::new(move|request,channel| {
            let runtime=peer_read_runtime.upgrade();
            Box::pin(async move {
                let runtime=runtime.ok_or(DataFlowError::Stopping)?;
                let _admission=runtime.admission.read().await;
                if runtime.stopping() {return Err(DataFlowError::Stopping);}
                if !runtime.healthy() {return Err(DataFlowError::Metadata("remote provider heartbeat is unconfirmed".into()));}
                runtime.serve_peer_session_read(request,channel).await
            })
        })),None).map(Some)
    }
    pub(super) fn bind_self_runtime(self:&Arc<Self>) {
        *self.self_weak.lock()=Some(Arc::downgrade(self));
        let mut sweeper=self.peer_sweeper.lock();
        if sweeper.is_none() {
            let weak=Arc::downgrade(self);
            let interval=Duration::from_millis(self.config.heartbeat_ms.clamp(200, 1000));
            if let Ok(task)=super::cleanup::Background::start(move |stop| async move {
                while stop.wait(interval).await {
                    let Some(runtime)=weak.upgrade() else {break;};
                    if runtime.stopping() {break;}
                    runtime.sweep_peer_sessions_once().await;
                }
            }) {
                *sweeper=Some(task);
            }
        }
    }
    pub(super) async fn attach_producer(&self, frame:&[u8], channel:std::os::unix::net::UnixStream)->Result<super::protocol::NativeReply> {
        use super::protocol::{NativeAttach, NativeReply};
        let request:NativeAttach=serde_json::from_slice(frame)?;
        let _admission=self.admission.read().await;
        if self.stopping() {return Err(DataFlowError::Stopping);}
        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
        match request {
            NativeAttach::Host(request)=> {
                if !request.host {return Err(DataFlowError::Invalid("Host attach must select host:true".into()));}
                let descriptor=self.transfers.export_native_host(request.owner,request.request,request.operation,request.participant,channel)?;
                use std::os::unix::fs::MetadataExt;
                let mut fds=Vec::new();let mut identities=HashMap::new();let mut views=Vec::new();
                for view in descriptor.views {
                    let meta=view.file.metadata()?;let key=(meta.dev(),meta.ino());
                    let index=*identities.entry(key).or_insert_with(||{let index=fds.len();fds.push(view.file);index});
                    let mut item = json!({"fd_index":index,"offset":view.offset,"bytes":view.bytes,"pool_bytes":view.pool_bytes});
                    if let Some(pool) = view.pool {
                        item["pool"] = json!(pool);
                    }
                    views.push(item);
                }
                if fds.len()>crate::sdk::ancillary::MAX_HOST_FDS {return Err(DataFlowError::Invalid("Host descriptor pool bound".into()));}
                Ok(NativeReply {data:json!({"fence_protocol":descriptor.fence_protocol,"read_only":descriptor.read_only,"views":views}),fds})
            },
            NativeAttach::Producer(wire)=>{
                let request = wire.inner;
                let descriptor = self.transfers.export_native_producer(request.owner,request.request,
                    request.operation,request.participant,channel)?;
                crate::memory::authorize_device_ipc_peer(&descriptor, wire.peer_tgid)?;
                Ok(NativeReply {data:serde_json::to_value(descriptor)?,fds:Vec::new()})
            },
            NativeAttach::Pool(wire)=>{
                let request = wire.inner;
                match self.transfers.export_pool_mapping(request.owner,request.request,request.operation,&request.pool,channel)? {
                    crate::memory::PoolDescriptor::Host {file,bytes,page_bytes}=>Ok(NativeReply {data:json!({"medium":"host","bytes":bytes,"page_bytes":page_bytes}),fds:vec![file]}),
                    crate::memory::PoolDescriptor::Device(descriptor)=>{
                        crate::memory::authorize_device_pool_peer(&descriptor, wire.peer_tgid)?;
                        Ok(NativeReply {data:json!({"medium":"device","descriptor":descriptor}),fds:Vec::new()})
                    }
                }
            }}
    }
    pub fn start(config: ServiceConfig) -> Result<Self> {
        // The only blocking adapter is the one-time daemon startup boundary.
        omni_native_runtime::task::block_on(Self::start_native(config))
    }
    async fn start_native(config: ServiceConfig) -> Result<Self> {
        config.validate()?;
        let epoch = u64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)
            .map_err(|_| DataFlowError::Invalid("clock before Unix epoch".into()))?.as_nanos())
            .map_err(|_| DataFlowError::Invalid("process epoch overflow".into()))?;
        let url=std::env::var(&config.redis_url_env).ok();
        let mut opened_metadata = RedisMetadata::open(config.metadata_mode,url.as_deref(),&config.namespace,
            config.metadata_domain.as_deref(),config.workers.min(32),Duration::from_millis(config.redis_timeout_ms))?;
        opened_metadata.set_session_scope(config.session_scope.clone())?;
        let metadata=Arc::new(opened_metadata);
        // All local lanes share exactly one authority. Redis lanes may retain
        // independent bounded sockets without introducing a local owner copy.
        let create_metadata=|connections| -> Result<RedisMetadata> {
            if metadata.is_local() {Ok(metadata.as_ref().clone())} else {
                let mut next = RedisMetadata::open(config.metadata_mode,url.as_deref(),&config.namespace,config.metadata_domain.as_deref(),connections,Duration::from_millis(config.redis_timeout_ms))?;
                next.set_session_scope(config.session_scope.clone())?;
                Ok(next)
            }
        };
        let peer_allowlist=config.remote.as_ref().map(|remote|super::remote::PeerAllowlist::from_static(&remote.allowed_peers));
        if let (Some(remote),Some(allowlist))=(&config.remote,&peer_allowlist) {
            metadata.configure_session_host_with_allowlist(remote.clone(),allowlist.clone(),config.endpoint.clone(),epoch)?;
        }
        metadata.set_matching(config.matching.clone())?;
        metadata.heartbeat_mm(&config.endpoint,epoch,config.provider_ttl_ms).await?;
        let identities: Vec<_> = config.resources.iter().map(|resource| PageIdentity {
            parameter: resource.parameter.clone().into(), revision: resource.revision.clone().into(), schema: resource.schema.clone().into(),
            component: resource.components[0].clone().into(), page_id: 0}).collect();
        // Establish distributed policy/liveness before allocating local pools.
        for (resource, identity) in config.resources.iter().zip(&identities) {
            if let Some(coverage)=&resource.layout_coverage {
                let components=coverage.canonical_component_digests()?;
                metadata.extend_complete_model_group(identity,coverage.validate(&resource)?,&components).await?;
                metadata.extend_complete_model_group(identity,vec![coverage.canonical_layout_id()?],&components).await?;
            }
            else {metadata.configure(identity, vec![resource.layout.clone()], vec![vec![resource.layout.clone()]]).await?;}
            register_resource_layouts(&metadata,identity,resource).await?;
            metadata.heartbeat(identity, &config.endpoint, epoch, config.provider_ttl_ms).await?;
        }
        let mut pools = HashMap::new();
        for pool in &config.pools {
            let storage = match &pool.storage {
                PoolStorage::Host => StorageMedium::Host { numa: None, pinned: false },
                PoolStorage::Device { ordinal, .. } => StorageMedium::Device { device: *ordinal },
                PoolStorage::File { volume, .. } => StorageMedium::File { volume: volume.clone() }};
            let location = Location { endpoint: config.endpoint.clone(), epoch, pool: pool.name.clone(), storage };
            pools.insert(pool.name.clone(), location);
        }
        macro_rules! configure_pools {
            ($value:expr) => {{
                let transport = $value;
                for pool in &config.pools {
                    let location = pools[&pool.name].clone();
                    match &pool.storage {
                        PoolStorage::Host => transport.register_location(location, pool.slots, pool.page_bytes)?,
                        PoolStorage::Device { kind, .. } if config.pool_domains.get(&pool.name)==Some(&super::registry::PoolDomain::Weight) =>
                            transport.register_weight_device_location_with_kind(location, pool.slots, pool.page_bytes, *kind)?,
                        PoolStorage::Device { kind, .. } => transport.register_device_location_with_kind(location, pool.slots, pool.page_bytes, *kind)?,
                        PoolStorage::File { directory, durability, .. } => transport.register_temporary_file_location(location, directory, pool.slots, pool.page_bytes, *durability)?}
                    if pool.reserved_prefix_slots!=0 {transport.reserve_pool_prefix(&pools[&pool.name],pool.reserved_prefix_slots)?;}
                }
                Arc::new(transport)
            }};
        }
        let transport: Arc<dyn Transport> = match &config.transport {
            TransportConfig::Local => configure_pools!(LocalTransport::for_endpoint(&config.endpoint, epoch)?),
            TransportConfig::Mooncake { library, host, port, protocol, timeout_ms } => {
                let native = NativeEngine::new(library, host, *port, *protocol)?;
                configure_pools!(MooncakeTransport::new(native, config.endpoint.clone(), epoch, Duration::from_millis(*timeout_ms))?)
            }
        };
        let replicas=Arc::new(ReplicaStore::with_metadata(transport.clone(),Some(metadata.clone())));
        replicas.set_matching_config(config.matching.clone());
        #[cfg(not(test))]
        if let Some(file_dir) = config.pools.iter().find_map(|pool| match &pool.storage {
            PoolStorage::File { directory, .. } if pool.page_bytes >= 4096 => Some(directory.clone()),
            _ => None,
        }) {
            let tracker = replicas.tier_cost_tracker().clone();
            let _ = omni_native_runtime::io::submit_blocking(move || {
                tracker.calibrate_local_file_probe(&file_dir);
            });
        }
        let external_kv_gc_report = Arc::new(Mutex::new(json!({"state": "disabled"})));
        let external_kv_gc_task = if let Some(external_kv_cfg) = config.external_kv.clone() {
            let device_target = config.pools.iter().find_map(|pool| match &pool.storage {
                PoolStorage::Device { kind, ordinal } => Some((*kind, *ordinal)),
                _ => None,
            });
            let store = crate::memory::ExternalKvStore::open_with_device(
                config.namespace.clone(),
                external_kv_cfg.clone(),
                device_target,
            )?;
            replicas.bind_external_kv(store.clone())?;
            *external_kv_gc_report.lock() = json!({
                "state": if external_kv_cfg.gc_interval_ms > 0 { "active" } else { "gc_disabled" },
                "base_dir": store.base_dir().display().to_string(),
                "ttl_secs": external_kv_cfg.ttl_secs,
                "max_capacity_bytes": external_kv_cfg.max_capacity_bytes});
            if external_kv_cfg.gc_interval_ms > 0 {
                let interval = Duration::from_millis(external_kv_cfg.gc_interval_ms);
                let gc_report = external_kv_gc_report.clone();
                Some(super::cleanup::Background::start(move |stop| async move {
                    while stop.wait(interval).await {
                        match store.run_gc_pass_async().await {
                            Ok(report) => {
                                *gc_report.lock() = json!({
                                    "state": "active",
                                    "base_dir": store.base_dir().display().to_string(),
                                    "stats": store.stats(),
                                    "last_gc": report});
                            }
                            Err(error) => {
                                *gc_report.lock() = json!({
                                    "state": "error",
                                    "base_dir": store.base_dir().display().to_string(),
                                    "error": error.to_string()});
                            }
                        }
                    }
                })?)
            } else {
                None
            }
        } else {
            None
        };
        for resource in &config.resources {
            for (component,spec) in &resource.component_layouts {replicas.register_component_layout(resource.layout.clone(),component.clone(),spec.clone())?;}
            if let Some(coverage)=&resource.layout_coverage {
                let canonical=coverage.canonical_layout_id()?;
                for (component,spec) in &coverage.declarations[0].canonical_component_layouts {
                    replicas.register_component_layout(canonical.clone(),component.clone(),spec.clone())?;
                }
                for declaration in &coverage.declarations {for (component,spec) in &declaration.component_layouts {
                    replicas.register_component_layout(declaration.layout.clone(),component.clone(),spec.clone())?;
                }}
            }
        }
        let copy_client=config.remote.as_ref().zip(peer_allowlist.as_ref())
            .map(|(remote,allowlist)|super::remote::RequestCopyClient::with_allowlist(remote,allowlist.clone())).transpose()?;
        let peer_session_client=config.remote.as_ref().zip(peer_allowlist.as_ref())
            .map(|(remote,allowlist)|super::remote::PeerSessionRemoteClient::with_allowlist(remote,allowlist.clone())).transpose()?.map(Arc::new);
        let peer_sessions=Arc::new(crate::global_param::peer_session::PeerSessionRegistry::new());
        let transfers=Arc::new(PhysicalTransfers::new(epoch,replicas.clone(),config.transfers.clone())?);
        if let Some(remote)=&config.remote {transfers.set_preload_receiver_capacity(remote.max_connections)?;}
        let materializer=config.remote.as_ref().map(|remote| {
            if remote.staging_pool.is_none() {
                for location in pools.values() {
                    if !transport.remote_direct(location)? {return Err(DataFlowError::Invalid("remote pool lacks direct capability and Host staging is not configured".into()));}
                }
            }
            let allowlist=peer_allowlist.clone().unwrap_or_else(||super::remote::PeerAllowlist::from_static(&remote.allowed_peers));
            let mut value=super::remote::RemoteMaterializer::with_allowlist(replicas.clone(),remote,allowlist,config.transfers.max_active_bytes)?;
            if let Some(name)=&remote.staging_pool {value=value.with_staging(pools.get(name).ok_or_else(||DataFlowError::Invalid("remote staging pool is not configured".into()))?.clone())?;}
            if let Some(peer_client)=&peer_session_client {value=value.with_peer_control(peer_client.clone());}
            Ok::<_, DataFlowError>(Arc::new(value) as Arc<dyn crate::global_param::transfers::SequenceMaterializer>)
        }).transpose()?;
        let materializer=Some(match materializer {
            Some(value)=>value,
            None=>{
                let mut value=super::remote::RemoteMaterializer::local(replicas.clone(),config.transfers.max_active_bytes)?;
                if let Some(name)=&config.local_staging_pool {
                    value=value.with_staging(pools.get(name).ok_or_else(||DataFlowError::Invalid("local staging pool is not configured".into()))?.clone())?;
                }
                Arc::new(value) as Arc<dyn crate::global_param::transfers::SequenceMaterializer>
            }});
        let registry=Arc::new(super::registry::Registry::new(&config,epoch));
        let global_refs=Arc::new(crate::global_param::request_refs::GlobalRequestRefs::new_with_reference_limit(epoch,config.transfers.max_records,config.global_reference_limit,replicas.clone())?);
        // Pool creation may be slow; refresh all resources before readiness.
        // Liveness renewal cannot queue behind foreground publication grants.
        // This bounded native Redis lane changes neither lease TTL nor failure
        // policy, and shares no extra ownership/cache authority.
        let heartbeat_metadata=create_metadata(1)?;
        heartbeat_metadata.heartbeat_batch(&identities,&config.endpoint,epoch,config.provider_ttl_ms).await?;
        let remote_peer_ip=config.remote.as_ref().map(|remote|remote.bind.ip());
        if let (Some(local_ip),Some(allowlist))=(remote_peer_ip,&peer_allowlist) {
            if let Ok(peers)=heartbeat_metadata.sync_remote_peers(local_ip,config.provider_ttl_ms.max(15_000).saturating_mul(3)).await {
                allowlist.replace_dynamic(peers);
            }
        }
        let heartbeat = Arc::new(Heartbeat { state: Mutex::new(HeartbeatState {
            healthy: true, last_success: Instant::now(), failures: 0, last_failure:None }) });
        let worker_state = heartbeat.clone(); let endpoint = config.endpoint.clone();
        let worker_transport = transport.clone();
        let tmp = Arc::new(crate::tmp_param::TmpParams::new(epoch, config.tmp.clone())?);
        let weights = Arc::new(crate::weight_share::WeightShare::new(epoch, config.weights.clone())?);
        let tmp_demotion_task = if !config.tmp_cache_tiers.is_empty() && config.tmp.max_cache_entries > 0 {
            let mut pool_tiers: HashMap<String, u8> = HashMap::with_capacity(pools.len());
            for (name, loc) in &pools {
                let rank = match loc.storage {
                    StorageMedium::Device { .. } => 0u8,
                    StorageMedium::Host { .. } => 1u8,
                    StorageMedium::File { .. } => 2u8,
                };
                pool_tiers.insert(name.clone(), rank);
            }
            let mut tier_targets: Vec<(String, u8, crate::tmp_param::TensorArena)> =
                Vec::with_capacity(config.tmp_cache_tiers.len());
            for tier_name in &config.tmp_cache_tiers {
                if let Some(pool_cfg) = config.pools.iter().find(|p| p.name == *tier_name) {
                    if let (Some(loc), Some(&rank)) = (pools.get(tier_name), pool_tiers.get(tier_name)) {
                        let arena = crate::tmp_param::TensorArena::new(
                            transport.clone(),
                            loc.clone(),
                            pool_cfg.page_bytes,
                        )?;
                        tier_targets.push((tier_name.clone(), rank, arena));
                    }
                }
            }
            if tier_targets.is_empty() {
                None
            } else {
                const MAX_DEMOTION_QUEUE: usize = 256;
                let queue: Arc<Mutex<std::collections::VecDeque<(String, String)>>> =
                    Arc::new(Mutex::new(std::collections::VecDeque::new()));
                let notify = Arc::new(omni_native_runtime::io::Notify::new());
                {
                    let q = queue.clone();
                    let n = notify.clone();
                    let max_target_rank = tier_targets.iter().map(|(_, r, _)| *r).max().unwrap_or(0);
                    let ranks = pool_tiers.clone();
                    tmp.set_demotion_notifier(Some(Arc::new(move |items: Vec<(String, String)>| {
                        let mut pushed = false;
                        {
                            let mut guard = q.lock();
                            for (key, source_pool) in items {
                                let src_rank = ranks.get(&source_pool).copied().unwrap_or(0);
                                if src_rank >= max_target_rank {
                                    continue;
                                }
                                if guard.len() >= MAX_DEMOTION_QUEUE {
                                    break;
                                }
                                guard.push_back((key, source_pool));
                                pushed = true;
                            }
                        }
                        if pushed {
                            n.notify_one();
                        }
                    })));
                }
                let demote_tmp = tmp.clone();
                let demote_q = queue.clone();
                let demote_n = notify.clone();
                Some(super::cleanup::Background::start(move |stop| async move {
                    while stop
                        .wait_or_notify(Duration::from_secs(60), &demote_n, {
                            let q = demote_q.clone();
                            move || !q.lock().is_empty()
                        })
                        .await
                    {
                        while !stop.stopped() {
                            let next = { demote_q.lock().pop_front() };
                            let Some((key, source_pool)) = next else { break; };
                            let Some((mut current_lease, aux)) =
                                demote_tmp.borrow_cached_tensor_for_demotion(&key, &source_pool)
                            else {
                                continue;
                            };
                            let src_rank = match current_lease.allocation().location.storage {
                                StorageMedium::Device { .. } => 0u8,
                                StorageMedium::Host { .. } => 1u8,
                                StorageMedium::File { .. } => 2u8,
                            };
                            for (target_pool, target_rank, target_arena) in &tier_targets {
                                if stop.stopped() {
                                    break;
                                }
                                if *target_rank <= src_rank {
                                    continue;
                                }
                                if demote_tmp.cache_has_pool(&key, target_pool) {
                                    if let Some((existing, _)) =
                                        demote_tmp.borrow_cached_tensor_for_demotion(&key, target_pool)
                                    {
                                        current_lease = existing;
                                    }
                                    continue;
                                }
                                let mut copied = target_arena
                                    .copy_batch(std::slice::from_ref(&current_lease))
                                    .await;
                                if matches!(copied, Err(DataFlowError::Capacity(_))) {
                                    if let Ok(bytes) = target_arena
                                        .copy_reservation_bytes(std::slice::from_ref(&current_lease))
                                    {
                                        let slots = bytes
                                            .div_ceil(target_arena.slot_bytes().max(1))
                                            .max(1);
                                        if demote_tmp
                                            .reclaim_location_idle(target_arena.location(), slots)
                                            > 0
                                        {
                                            copied = target_arena
                                                .copy_batch(std::slice::from_ref(&current_lease))
                                                .await;
                                        }
                                    }
                                }
                                match copied {
                                    Ok(mut leases) if !leases.is_empty() => {
                                        let demoted = leases.remove(0);
                                        if demote_tmp.publish_demoted_tensor_cache(
                                            key.clone(),
                                            demoted.clone(),
                                            aux.clone(),
                                        ) {
                                            current_lease = demoted;
                                        }
                                    }
                                    _ => break,
                                }
                            }
                        }
                    }
                })?)
            }
        } else {
            None
        };
        let interval = Duration::from_millis(config.heartbeat_ms); let ttl = config.provider_ttl_ms;
        // One cursor step per tick, with an extra full liveness interval as
        // grace. Maintenance has its own connection, never the heartbeat lane.
        let mut cleanup_metadata=create_metadata(1)?;
        cleanup_metadata.share_subscription_cleanup(&metadata);
        cleanup_metadata.share_matching(&metadata);
        cleanup_metadata.share_session_replicas(&metadata);
        let cleanup = super::cleanup::CleanupWorker::start(
            transfers.clone(),replicas.clone(),cleanup_metadata,
            Duration::from_millis(config.matching.sync_interval_ms),Duration::from_millis(config.matching.host_refresh_interval_ms),Duration::from_millis(config.heartbeat_ms.max(500)), ttl)?;
        let heartbeat_registry=registry.clone();
        let heartbeat_allowlist=peer_allowlist.clone();
        let heartbeat_task = super::cleanup::Background::start(move |stop| async move {
            while stop.wait(interval).await {
                let failure=if worker_transport.healthy() {
                    heartbeat_metadata.heartbeat_batch(&heartbeat_registry.identities(), &endpoint, epoch, ttl).await.err().map(|error|error.to_string())
                } else {Some("physical transport is unhealthy".into())};
                let healthy=failure.is_none();
                if healthy {
                    if let (Some(local_ip),Some(allowlist))=(remote_peer_ip,&heartbeat_allowlist) {
                        if let Ok(peers)=heartbeat_metadata.sync_remote_peers(local_ip,ttl.max(15_000).saturating_mul(3)).await {
                            allowlist.replace_dynamic(peers);
                        }
                    }
                }
                {
                    let mut state = worker_state.state.lock();
                    let was_healthy = state.healthy;
                    state.healthy = healthy;
                    if healthy { state.last_success = Instant::now(); }
                    else { state.failures = state.failures.saturating_add(1);state.last_failure=failure; }
                    if was_healthy && !healthy {
                        eprintln!(
                            "[ERROR] [data_flow] MM heartbeat transitioned unhealthy: endpoint={} transport_healthy={} failures={} reason={:?}",
                            endpoint, worker_transport.healthy(), state.failures, state.last_failure
                        );
                    } else if !was_healthy && healthy {
                        eprintln!(
                            "[INFO] [data_flow] MM heartbeat recovered: endpoint={} failures={}",
                            endpoint, state.failures
                        );
                    }
                }
                // MM heartbeats describe only this resource service. Compute
                // deployment health/restarts belong to the LLM master; a peer
                // outage must not stop local global-param/preload service.
            }
        })?;
        let capacity=super::capacity::CapacityQuorums::new(
            config.registration.as_ref().map_or(config.resources.len(),|r|r.max_resources),
            Duration::from_millis(config.model_registration_timeout_ms),
        );
        let observer=super::observability::Observer::new(config.endpoint.clone(),epoch);
        transfers.bind_peer_sessions(&peer_sessions);
        if let Some(client) = &peer_session_client {
            transfers.bind_peer_page_lookup(client.clone());
        }
        Ok(Self { observer,copy_client,peer_session_client,peer_allowlist,peer_sessions,peer_sweeper:Mutex::new(None),self_weak:Mutex::new(None),config, replicas, transfers, epoch, registry,workspaces:Arc::new(model_workspace::Workspaces::default()),capacity,tiers:Mutex::new(None),tier_report:Mutex::new(json!({"state":"disabled"})), transport, metadata,materializer,tmp, weights, global_refs, heartbeat, heartbeat_task,
            cleanup, external_kv_gc_task, external_kv_gc_report, tmp_demotion_task, admission: AsyncRwLock::new(()), stopping: AtomicBool::new(false),foreground_quiet_until:Mutex::new(Instant::now()) })
    }
    pub fn stopping(&self) -> bool { self.stopping.load(Ordering::Acquire) }
    fn healthy(&self) -> bool {
        let state = self.heartbeat.state.lock();
        self.transport.healthy() && state.healthy && state.last_success.elapsed() < Duration::from_millis(self.config.provider_ttl_ms / 2)
    }
    fn transfer_stall_timeout() -> Option<Duration> {
        static TIMEOUT: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
        *TIMEOUT.get_or_init(|| {
            match std::env::var("OMNI_FLOW_V2_TRANSFER_STALL_TIMEOUT_S") {
                Ok(raw) => {
                    let trimmed = raw.trim().to_ascii_lowercase();
                    if matches!(trimmed.as_str(), "" | "0" | "disabled" | "none" | "off" | "false") {
                        None
                    } else if let Ok(secs) = trimmed.parse::<f64>() {
                        if secs.is_finite() && secs > 0.0 {
                            Some(Duration::from_secs_f64(secs))
                        } else {
                            None
                        }
                    } else {
                        Some(Duration::from_secs(120))
                    }
                }
                Err(_) => Some(Duration::from_secs(120)),
            }
        })
    }
    fn transfer_stall_status(&self) -> Option<(usize, Duration)> {
        let timeout = Self::transfer_stall_timeout()?;
        self.transfers.stall_status(timeout)
    }
    fn check_liveness(&self) -> Value {
        let stopping = self.stopping();
        let daemon_healthy = self.healthy() && !stopping;
        let inflight = self.transfers.inflight_hint();
        let busy = inflight > 0
            || self.global_refs.held_references() > 0
            || self.global_refs.private_reserved_pages() > 0
            || self.tmp.active_owners() > 0;
        if !daemon_healthy {
            return json!({
                "healthy": false,
                "ready": false,
                "busy": busy,
                "state": "unhealthy",
                "detail": if stopping { "mm stopping" } else { "transport or metadata heartbeat unhealthy" },
                "inflight_transfers": inflight,
                "stall_seconds": 0.0
            });
        }
        if let Some((stalled_inflight, elapsed)) = self.transfer_stall_status() {
            let stall_secs = (elapsed.as_secs_f64() * 1000.0).round() / 1000.0;
            return json!({
                "healthy": false,
                "ready": false,
                "busy": true,
                "state": "stalled",
                "detail": format!("transfer scheduler stalled: {stalled_inflight} inflight transfer(s) with no progress for {:.1}s", elapsed.as_secs_f64()),
                "inflight_transfers": stalled_inflight,
                "stall_seconds": stall_secs
            });
        }
        json!({
            "healthy": true,
            "ready": true,
            "busy": busy,
            "state": if busy { "busy" } else { "idle" },
            "detail": "ok",
            "inflight_transfers": inflight,
            "stall_seconds": 0.0
        })
    }
    fn check_tmp_health(&self, probe_bytes: Option<usize>) -> Value {
        let used_bytes = self.tmp.used_bytes();
        let capacity_bytes = self.tmp.capacity_bytes();
        let active_owners = self.tmp.active_owners();
        let stopping = self.stopping();
        let daemon_healthy = self.healthy() && !stopping;
        let requested = probe_bytes.unwrap_or(64).clamp(1, 4096);
        if !daemon_healthy {
            return json!({
                "healthy": false,
                "busy": false,
                "state": "unhealthy",
                "detail": if stopping { "mm stopping" } else { "transport or metadata heartbeat unhealthy" },
                "probe_allocated_bytes": 0,
                "used_bytes": used_bytes,
                "capacity_bytes": capacity_bytes,
                "active_owners": active_owners});
        }
        let probe_size = requested.min(capacity_bytes.max(1));
        let probe_result = (|| -> Result<usize> {
            let owner = self.tmp.open()?;
            let publish = self.tmp.publish_batch(
                owner,
                vec![crate::tmp_param::TmpOutput {
                    name: "__mm_health_probe__".into(),
                    bytes: vec![0u8; probe_size]}],
            );
            let close_res = self.tmp.close(owner);
            let leases = publish?;
            drop(leases);
            close_res?;
            Ok(probe_size)
        })();
        match probe_result {
            Ok(bytes) => {
                let busy = active_owners > 0 || used_bytes > 0;
                json!({
                    "healthy": true,
                    "busy": busy,
                    "state": if busy { "busy" } else { "idle" },
                    "detail": "tmp allocation probe ok",
                    "probe_allocated_bytes": bytes,
                    "used_bytes": self.tmp.used_bytes(),
                    "capacity_bytes": capacity_bytes,
                    "active_owners": self.tmp.active_owners()})
            }
            Err(DataFlowError::Busy(msg)) | Err(DataFlowError::Exhausted(msg)) => {
                // Temporary capacity saturation under active traffic means the
                // allocator is alive and busy, not dead.
                let busy = active_owners > 0 || used_bytes > 0;
                json!({
                    "healthy": busy,
                    "busy": busy,
                    "state": if busy { "busy" } else { "unhealthy" },
                    "detail": format!("tmp probe under capacity pressure: {msg}"),
                    "probe_allocated_bytes": 0,
                    "used_bytes": self.tmp.used_bytes(),
                    "capacity_bytes": capacity_bytes,
                    "active_owners": self.tmp.active_owners()})
            }
            Err(error) => json!({
                "healthy": false,
                "busy": false,
                "state": "unhealthy",
                "detail": format!("tmp allocation probe failed: {error}"),
                "probe_allocated_bytes": 0,
                "used_bytes": self.tmp.used_bytes(),
                "capacity_bytes": capacity_bytes,
                "active_owners": self.tmp.active_owners()})}
    }
    fn check_global_health(&self, preferred_pool: Option<&str>) -> Value {
        let stopping = self.stopping();
        let daemon_healthy = self.healthy() && !stopping;
        let held_refs = self.global_refs.held_references();
        let private_pages = self.global_refs.private_reserved_pages();
        let quarantined_pages = self.global_refs.private_quarantined_pages();
        let transfers_busy = self.transfers.blocks_shutdown();
        let busy = held_refs > 0 || private_pages > 0 || transfers_busy;
        if !daemon_healthy {
            return json!({
                "healthy": false,
                "busy": busy,
                "state": "unhealthy",
                "detail": if stopping { "mm stopping" } else { "transport or metadata heartbeat unhealthy" },
                "probe_pool": Value::Null,
                "probe_allocated_bytes": 0,
                "held_references": held_refs,
                "private_reserved_pages": private_pages,
                "quarantined_pages": quarantined_pages});
        }
        if let Some((stalled_inflight, elapsed)) = self.transfer_stall_status() {
            return json!({
                "healthy": false,
                "busy": true,
                "state": "stalled",
                "detail": format!("transfer scheduler stalled: {stalled_inflight} inflight transfer(s) with no progress for {:.1}s", elapsed.as_secs_f64()),
                "probe_pool": Value::Null,
                "probe_allocated_bytes": 0,
                "held_references": held_refs,
                "private_reserved_pages": private_pages,
                "quarantined_pages": quarantined_pages});
        }
        let Some(pool) = self.registry.ready_local_global_pool(preferred_pool) else {
            return json!({
                "healthy": true,
                "busy": busy,
                "state": if busy { "busy" } else { "idle" },
                "detail": "no local global pool registered; transport and heartbeat healthy",
                "probe_pool": Value::Null,
                "probe_allocated_bytes": 0,
                "held_references": held_refs,
                "private_reserved_pages": private_pages,
                "quarantined_pages": quarantined_pages});
        };
        let pool_name = pool.config.name.clone();
        let page_bytes = pool.config.page_bytes.max(1);
        let location = self.registry.location(&pool.config);
        let probe_res: Result<(usize, Result<()>)> = if let Some(group_name) = pool.aligned_group.as_deref() {
            let members = self.registry.ready_aligned_group_pools(group_name);
            if members.is_empty() {
                return json!({
                    "healthy": true,
                    "busy": busy,
                    "state": if busy { "busy" } else { "idle" },
                    "detail": "aligned global pool group not bound yet; transport and heartbeat healthy",
                    "probe_pool": pool_name,
                    "probe_allocated_bytes": 0,
                    "held_references": held_refs,
                    "private_reserved_pages": private_pages,
                    "quarantined_pages": quarantined_pages});
            }
            let requests: Vec<(Location, usize, usize)> = members
                .iter()
                .map(|member| (self.registry.registered_location(member), member.config.page_bytes.max(1), 1))
                .collect();
            let total_bytes: usize = requests.iter().map(|(_, bytes, _)| *bytes).sum();
            self.transport.allocate_aligned_group(&requests).map(|groups| {
                let flat: Vec<_> = groups.into_iter().flatten().collect();
                (total_bytes, self.transport.free_group(&flat))
            })
        } else {
            self.transport.allocate_replica(&location, page_bytes).map(|alloc| {
                (page_bytes, self.transport.free_replica(&alloc))
            })
        };
        match probe_res {
            Ok((allocated_bytes, free_res)) => {
                match free_res {
                    Ok(()) => json!({
                        "healthy": true,
                        "busy": busy,
                        "state": if busy { "busy" } else { "idle" },
                        "detail": "global allocation probe ok",
                        "probe_pool": pool_name,
                        "probe_allocated_bytes": allocated_bytes,
                        "held_references": held_refs,
                        "private_reserved_pages": private_pages,
                        "quarantined_pages": quarantined_pages}),
                    Err(err) => json!({
                        "healthy": false,
                        "busy": busy,
                        "state": "unhealthy",
                        "detail": format!("global probe free failed: {err}"),
                        "probe_pool": pool_name,
                        "probe_allocated_bytes": allocated_bytes,
                        "held_references": held_refs,
                        "private_reserved_pages": private_pages,
                        "quarantined_pages": quarantined_pages})}
            }
            Err(DataFlowError::Busy(msg)) | Err(DataFlowError::Exhausted(msg)) => json!({
                "healthy": busy,
                "busy": busy,
                "state": if busy { "busy" } else { "unhealthy" },
                "detail": format!("global probe under capacity pressure: {msg}"),
                "probe_pool": pool_name,
                "probe_allocated_bytes": 0,
                "held_references": held_refs,
                "private_reserved_pages": private_pages,
                "quarantined_pages": quarantined_pages}),
            Err(err) => json!({
                "healthy": false,
                "busy": busy,
                "state": "unhealthy",
                "detail": format!("global allocation probe failed: {err}"),
                "probe_pool": pool_name,
                "probe_allocated_bytes": 0,
                "held_references": held_refs,
                "private_reserved_pages": private_pages,
                "quarantined_pages": quarantined_pages})}
    }
    pub(super) fn page(&self, resource: &str, component: &str, page_id: u64) -> Result<(PageIdentity, String)> {
        self.registry.page(resource,component,page_id)
    }
    fn resource_pages_cached<'a>(&self,resources:&'a mut HashMap<String,super::registry::ResourcePages>,
        resource:&str)->Result<&'a super::registry::ResourcePages> {
        if !resources.contains_key(resource) {
            resources.insert(resource.into(),self.registry.resource_pages(resource)?);
        }
        Ok(&resources[resource])
    }
    pub(super) fn page_cached(&self,resources:&mut HashMap<String,super::registry::ResourcePages>,
        resource:&str,component:&str,page_id:u64)->Result<(PageIdentity,String)> {
        let resource=self.resource_pages_cached(resources,resource)?;
        Ok((resource.page(component,page_id)?,resource.layout.clone()))
    }
    fn producer_pages(&self,pages:Vec<super::transfers::ProducerPage>)->Result<Vec<PageIdentity>> {
        let mut resources=HashMap::new();
        pages.into_iter().map(|page| {
            self.resource_pages_cached(&mut resources,&page.resource)?.page(&page.component,page.page_id)
        }).collect()
    }
    fn producer_page_set(&self,set:super::transfers::ProducerPageSet)->Result<Vec<PageIdentity>> {
        let total=set.components.len().checked_mul(set.page_ids.len())
            .ok_or_else(||DataFlowError::Invalid("producer page set count overflow".into()))?;
        let mut resources=HashMap::new();
        let mut pages=Vec::with_capacity(total);
        for target in set.components {
            let template=self.resource_pages_cached(&mut resources,&target.resource)?.page(&target.component,0)?;
            for &page_id in &set.page_ids {
                pages.push(PageIdentity {page_id,..template.clone()});
            }
        }
        Ok(pages)
    }
    fn producer_seal_plans(&self,items:Vec<super::transfers::ProducerSeal>)->Result<Vec<(u64,Vec<PageIdentity>,Vec<usize>)>> {
        use crate::global_param::limits::{MAX_SEAL_FRAME_ITEMS,MAX_SEAL_FRAME_PAGES};
        let count=items.iter().try_fold(0usize,|count,item|item.page_count().map(|pages|count.saturating_add(pages)))?;
        if items.is_empty() || items.len()>MAX_SEAL_FRAME_ITEMS || count>MAX_SEAL_FRAME_PAGES
            || items.iter().map(|item|item.producer_operation).collect::<std::collections::HashSet<_>>().len()!=items.len() {
            return Err(DataFlowError::Invalid("native producer seal batch bounds/duplicates".into()));
        }
        items.into_iter().map(|item|self.producer_seal_pages(item)).collect()
    }
    fn admit_and_seal_producers(&self,owner:crate::lifecycle::OwnerToken,request:u64,items:Vec<super::transfers::ProducerSeal>,admissions:Vec<super::transfers::PublicationAdmission>)->Result<()> {
        use crate::global_param::limits::MAX_SEAL_FRAME_ITEMS;
        if !admissions.is_empty() && !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
        let plans=self.producer_seal_plans(items)?;
        let declared=plans.iter().map(|(operation,_,_)|*operation).collect::<std::collections::HashSet<_>>();
        if admissions.len()>MAX_SEAL_FRAME_ITEMS || admissions.iter().any(|a|!declared.contains(&a.producer_operation))
            || admissions.iter().map(|a|a.producer_operation).collect::<std::collections::HashSet<_>>().len()!=admissions.len() {
            return Err(DataFlowError::Invalid("seal admission bounds/identities".into()));
        }
        for a in admissions {
            self.transfers.submit_publication_fence_with_completion(owner,request,a.producer_operation,a.parent_operation,
                crate::global_param::transfers::ProducerPlan {allocation_operation:a.allocation_operation,ranks:a.ranks,pages:vec![]},
                self.global_refs.clone(),a.request_staging,false)?;
        }
        self.transfers.seal_native_producer_batch(owner,request,plans)
    }
    fn producer_seal_pages(&self,item:super::transfers::ProducerSeal)->Result<(u64,Vec<PageIdentity>,Vec<usize>)> {
        let count=item.page_count()?;
        let pages=if let Some(legacy)=item.pages {self.producer_pages(legacy)?}
        else if let Some(set)=item.page_set {self.producer_page_set(set)?}
        else {
            let mut resources=HashMap::new();let mut pages=Vec::with_capacity(count);
            for group in item.page_groups.expect("validated exclusive page representation") {
                // Registered components and resource schemas are immutable in
                // this admission scope. Resolve the complete template once.
                let template=self.resource_pages_cached(&mut resources,&group.resource)?.page(&group.component,0)?;
                for page_id in group.page_ids {pages.push(PageIdentity {page_id,..template.clone()});}
            }
            pages
        };
        Ok((item.producer_operation,pages,item.indices))
    }
    pub(super) fn replica(&self,pool:&str,layout:&str)->Result<ReplicaKey> {
        self.registry.check_model_admission(&[pool.to_owned()])?;
        self.registered_replica(pool,layout)
    }
    /// Resolve one operation's targets after checking each selected model
    /// domain once. Physical pool readiness is still checked for every target;
    /// no admission decision or registration scope escapes this call.
    pub(super) fn replicas<'a>(&self,targets:impl IntoIterator<Item=(&'a str,&'a str)>)->Result<Vec<ReplicaKey>> {
        let targets=targets.into_iter().collect::<Vec<_>>();
        Ok(self.registry.resolve_global_replicas(&targets)?.into_iter().map(|(key,_)|key).collect())
    }
    pub(super) fn replicas_with_page_bytes<'a>(&self,targets:&[(&'a str,&'a str)])->Result<Vec<(ReplicaKey,usize)>> {
        self.registry.resolve_global_replicas(targets)
    }
    fn registered_replica(&self, pool: &str, layout: &str) -> Result<ReplicaKey> {
        let pool=self.registry.pool(pool)?;
        if pool.domain!=super::registry::PoolDomain::Global {return Err(DataFlowError::Invalid("Global cannot use a Tmp/Weight pool".into()));}
        self.registry.require_aligned_ready(&pool)?;
        Ok(ReplicaKey { location:self.registry.location(&pool.config), layout: layout.into() })
    }
    pub(super) fn pool_config(&self,name:&str)->Result<super::config::PoolConfig> {
        Ok(self.registry.pool(name)?.config)
    }
    pub(super) fn tensor_arena(&self,name:&str,kind:&str)->Result<crate::tmp_param::TensorArena> {
        let pool=self.registry.pool(name)?;
        let domain=match kind {"tmp"=>super::registry::PoolDomain::Tmp,"weight"=>super::registry::PoolDomain::Weight,_=>return Err(DataFlowError::Invalid("tensor pool domain".into()))};
        if pool.domain!=domain {return Err(DataFlowError::Invalid("physical pool belongs to another resource domain".into()));}
        crate::tmp_param::TensorArena::new(self.transport.clone(),self.registry.location(&pool.config),pool.config.page_bytes)
    }
    pub(super) fn tensor_staging_arena(&self)->Result<Option<crate::tmp_param::TensorArena>> {
        self.registry.host_tensor_pool().map(|pool|self.tensor_arena(&pool.config.name,"tmp")).transpose()
    }
    fn transfer_plan(&self, item: super::transfers::TransferItem) -> Result<TransferPlan> {
        let (page, layout) = self.page(&item.resource, &item.component, item.page_id)?;
        Ok(TransferPlan { page, source: self.replica(&item.source, &layout)?, target: self.replica(&item.target, &layout)?,
            kind: item.kind, retire_source: item.retire_source, queue_timeout: item.queue_timeout_ms.map(Duration::from_millis) })
    }
    fn allocation_plan(&self,item:super::transfers::AllocationItem)->Result<(u64,crate::global_param::replicas::AllocationPlan)> {
        self.registry.check_model_admission(&[item.target.clone(),item.source.clone()])?;
        self.allocation_plan_cached(item,&mut HashMap::new())
    }
    fn allocation_plan_cached(&self,item:super::transfers::AllocationItem,
        resources:&mut HashMap<String,super::registry::ResourcePages>)->Result<(u64,crate::global_param::replicas::AllocationPlan)> {
        let plan=self.allocation_plan_shared_cached(&item.resource,&item.component,&item.source,&item.target,
            item.read_page_ids.into(),item.cow_page_ids,item.scratch_pages,resources)?;
        Ok((item.operation,plan))
    }
    fn allocation_plan_shared_cached(&self,resource:&str,component:&str,source:&str,target:&str,
        read_page_ids:std::sync::Arc<[u64]>,cow_page_ids:Vec<u64>,scratch_pages:usize,
        resources:&mut HashMap<String,super::registry::ResourcePages>)->Result<crate::global_param::replicas::AllocationPlan> {
        let (template,layout)=self.page_cached(resources,resource,component,0)?;
        let target_key=self.registered_replica(target,&layout)?;
        let source_key=if source==target {target_key.clone()} else {self.registered_replica(source,&layout)?};
        let page_bytes=self.pool_config(target)?.page_bytes;
        crate::global_param::replicas::AllocationPlan::from_shared_ids(&template,target_key,source_key,page_bytes,
            read_page_ids,cow_page_ids,scratch_pages)
    }
    fn prefix_templates(&self,components:&[super::global::PrefixComponent],page_count:usize)->Result<Vec<crate::global_param::request_refs::PageRef>> {
        if components.is_empty() || components.len()>super::models::MAX_MODEL_COMPONENTS || page_count==0
            || components.len().checked_mul(page_count).is_none_or(|n|n>1_048_576) {
            return Err(DataFlowError::Invalid("global prefix batch".into()));
        }
        let mut resources=HashMap::new();
        let templates=components.iter().map(|c|self.page_cached(&mut resources,&c.resource,&c.component,0)).collect::<Result<Vec<_>>>()?;
        let keys=self.replicas(components.iter().zip(&templates).map(|(c,(_,layout))|(c.pool.as_str(),layout.as_str())))?;
        Ok(templates.into_iter().zip(keys).map(|((template,_),key)|(template,key)).collect())
    }
    fn allocation_group(&self,owner:crate::lifecycle::OwnerToken,request:u64,item:super::transfers::AllocationGroupItem)->Result<(u64,crate::global_param::allocation_group::AllocationGroup)> {
        use crate::global_param::allocation_group::{AllocationBranch,AllocationGroup};
        let item=item.resolve_page_sets()?;
        if item.branches.is_empty() || item.branches.len()>crate::types::MAX_MODEL_COMPONENTS {return Err(DataFlowError::Invalid("allocation group component bound".into()));}
        let pools=item.branches.iter().map(|branch|branch.target.clone()).collect::<Vec<_>>();
        if !item.persistent_workspace || !self.workspaces.authorizes_allocation(owner,request,&pools) {
            let access=item.branches.iter().flat_map(|branch|[branch.source.clone(),branch.target.clone()]).collect::<Vec<_>>();
            self.registry.check_model_admission(&access)?;
            self.bind_management_allocation(owner,request,&pools)?;
        }
        let mut resources=HashMap::new();
        let branches=item.branches.into_iter().map(|b| {
            let plan=self.allocation_plan_shared_cached(&b.resource,&b.component,&b.source,&b.target,
                b.read_page_ids.expect("resolved allocation page IDs"),b.cow_page_ids,b.scratch_pages,&mut resources)?;
            Ok(AllocationBranch {branch:b.branch,plan})
        }).collect::<Result<Vec<_>>>()?;
        Ok((item.operation,AllocationGroup {persistent_workspace:item.persistent_workspace,reuse:item.reuse,branches,aligned:item.aligned}))
    }
    pub(super) fn open_owner(&self) -> Result<crate::global_param::transfers::OwnerToken> {
        if self.stopping() { return Err(DataFlowError::Stopping); }
        let owner = self.transfers.open_owner()?;
        if let Err(error) = self.transfers.bind_owner_resources(owner, |closed| {
            let global = super::global::bind(self.global_refs.clone(), owner, closed.clone())?;
            let tmp = super::tmp::bind(self.tmp.clone(), owner, closed.clone())?;
            let weights = super::weights::bind(self.weights.clone(), owner, closed)?;
            // One aggregate guard, retired on the existing off-lock drain lane.
            // Failed later binding drops earlier scopes before returning.
            Ok(Arc::new(request_runtime::OwnerResources {
                _scopes:(weights,tmp,global),tmp:self.tmp.clone(),global:self.global_refs.clone(),owner}))
        }) {
            let _ = self.transfers.close_owner(owner);
            return Err(error);
        }
        Ok(owner)
    }
    pub(super) fn close_owner(&self, owner: crate::global_param::transfers::OwnerToken) -> Result<()> {
        // Connection teardown must remain valid during shutdown, too.
        if let Some(runtime)=self.self_weak.lock().as_ref().and_then(std::sync::Weak::upgrade) {
            runtime.on_owner_closed_peer_sessions(owner);
        }
        self.transfers.close_owner(owner)
    }
    pub(super) async fn observe_tensor_producer(&self,owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,wait_ms:u64)->Result<Value> {
        if wait_ms>1000 {return Err(DataFlowError::Invalid("observation duration bound".into()));}
        if wait_ms==0 {return Ok(json!({"views":self.transfers.wait_tensor_producer_layout(owner,request,operation).await?}));}
        match omni_native_runtime::io::timeout_future(std::time::Duration::from_millis(wait_ms),
            self.transfers.wait_tensor_producer_layout(owner,request,operation))?.await {
            Ok(result)=>Ok(json!({"views":result?})),
            Err(_)=>Ok(json!({"views":null}))}
    }
    pub(super) async fn observe_operations(&self, owner:crate::lifecycle::OwnerToken, request:u64, operations:Vec<u64>, wait_ms:Option<u64>, native_completion:bool) -> Result<super::protocol::ObservationReply> {
        if wait_ms.is_some_and(|ms|ms > 1000) { return Err(DataFlowError::Invalid("observation duration bound".into())); }
        use super::observability::{OperationIdentity,OperationOutcome};
        // Disabled observation adds no span vector allocation or clock reads.
        let mut timing=if self.observer.operations_enabled() {operations.iter().filter_map(|operation|
            self.observer.operation(OperationIdentity {owner,request,operation:*operation},"receipt_observation")
                .map(|span|(*operation,span))).collect::<Vec<_>>()}else{Vec::new()};
        let result = match wait_ms {
            None => self.transfers.poll_request_projection(owner,request,Some(&operations),native_completion),
            Some(0) => self.transfers.wait_request_projection(owner,request,&operations,native_completion).await,
            Some(ms) => match omni_native_runtime::io::timeout_future(std::time::Duration::from_millis(ms),
                self.transfers.wait_request_projection(owner,request,&operations,native_completion))?.await {
                Ok(result) => result,
                Err(_) => self.transfers.poll_request_projection(owner,request,Some(&operations),native_completion)}};
        for (operation,span) in &mut timing {
            span.finish(match &result {
                Ok(reports)=>reports.iter().find(|report|report.operation==*operation)
                    .map(|report|OperationOutcome::from_status(&report.status)).unwrap_or(OperationOutcome::ObservationError),
                Err(_)=>OperationOutcome::ObservationError});
        }
        Ok(super::protocol::ObservationReply::Operations {operations:result?})
    }
    pub(super) async fn observe_request_release(&self, owner:crate::lifecycle::OwnerToken, request:u64, wait_ms:u64) -> Result<Value> {
        if wait_ms>1000 { return Err(DataFlowError::Invalid("observation duration bound".into())); }
        let released=if wait_ms==0 {self.transfers.wait_request_released(owner,request).await?;true} else {match omni_native_runtime::io::timeout_future(std::time::Duration::from_millis(wait_ms),
            self.transfers.wait_request_released(owner,request))?.await {
            Ok(result)=>{ result?; true },
            Err(_)=>self.transfers.request_release_status(owner,request)?}};
        if released {Ok(json!({"released":true}))} else {self.transfers.request_release_observation(owner,request)}
    }
    pub async fn dispatch(self:&Arc<Self>, request: ServiceRequest) -> Result<Value> {
        if matches!(request, ServiceRequest::TransportLimits) {
            return Ok(json!({"max_frame_bytes":self.config.max_frame_bytes}));
        }
        if matches!(request, ServiceRequest::Health) {
            let stall = self.transfer_stall_status();
            let healthy = self.healthy() && stall.is_none(); let state = self.heartbeat.state.lock();
            let cleanup = self.cleanup.stats();
            return Ok(json!({"ready": healthy && !self.stopping(), "stopping": self.stopping(),
                "transfer_stalled": stall.is_some(),
                "transfer_stall_seconds": stall.map(|(_, d)| (d.as_secs_f64() * 1000.0).round() / 1000.0).unwrap_or(0.0),
                "metadata_mode":if self.metadata.is_local() {"local"} else {"redis"},
                "endpoint": self.config.endpoint, "epoch": self.epoch.to_string(), "heartbeat_failures": state.failures, "last_heartbeat_failure":state.last_failure,
                "remote_address": self.config.remote.as_ref().map(|remote|remote.bind.to_string()),
                "tmp_used_bytes": self.tmp.used_bytes(), "tmp_active_owners": self.tmp.active_owners(),
                "tmp_cached_entries": self.tmp.cached_entries(),
                "global_held_references": self.global_refs.held_references(),
                "peer_active_sessions": self.peer_sessions.active_count(),
                "global_private_reserved_pages": self.global_refs.private_reserved_pages(),
                "allocation_scheduler": self.transfers.allocation_diagnostics(),
                "redis_descriptor_leases": self.metadata.lease_diagnostics(),
                "session_metadata_publication":self.metadata.session_metadata_publication_diagnostics(),
                "global_private_quarantined_pages": self.global_refs.private_quarantined_pages(),
                "weight_used_bytes": self.weights.used_bytes(),
                "transfer_quarantined_bytes": self.transfers.quarantined_bytes(),
                "tier_maintenance":self.tier_report.lock().clone(),
                "external_kv": self.replicas.external_kv().map(|store| json!({
                    "base_dir": store.base_dir().display().to_string(),
                    "stats": store.stats(),
                    "gc": self.external_kv_gc_report.lock().clone()})).unwrap_or_else(|| json!({"state": "disabled"})),
                "cleanup_removed": cleanup.removed, "cleanup_failures": cleanup.failures,
                "cleanup_scanned_pages": cleanup.pages, "cleanup_scan_cycles": cleanup.cycles,
                "transport": match self.config.transport { TransportConfig::Local => "local", TransportConfig::Mooncake { .. } => "mooncake" }}));
        }
        if matches!(request, ServiceRequest::Liveness) {
            return Ok(self.check_liveness());
        }
        if let ServiceRequest::TmpHealth { probe_bytes } = request {
            return Ok(self.check_tmp_health(probe_bytes));
        }
        if let ServiceRequest::GlobalHealth { pool } = request {
            return Ok(self.check_global_health(pool.as_deref()));
        }
        if let ServiceRequest::RecordComputeObservation {
            parameter,
            resource,
            prefix_tokens,
            extend_tokens,
            compute_us,
            active_inflight,
        } = request
        {
            let resolved_param = parameter
                .filter(|p| !p.is_empty())
                .or_else(|| {
                    resource
                        .as_deref()
                        .and_then(|res| self.registry.resource(res).ok())
                        .map(|r| r.parameter)
                });
            if let Some(param) = resolved_param {
                let policy = self.replicas.match_policy_for(&param);
                if !policy.prefix_cost.enabled {
                    return Ok(json!({
                        "recorded": false,
                        "parameter": param,
                        "prefix_cost_enabled": false,
                    }));
                }
                self.replicas.record_compute_observation(
                    &param,
                    prefix_tokens,
                    extend_tokens,
                    compute_us as f64,
                    active_inflight,
                );
                return Ok(json!({
                    "recorded": true,
                    "parameter": param,
                    "prefix_cost_enabled": true,
                }));
            }
            return Ok(json!({"recorded": false}));
        }
        if let ServiceRequest::TierCostSnapshot { parameter } = request {
            return Ok(serde_json::to_value(
                self.replicas.tier_cost_snapshot(parameter.as_deref()),
            )?);
        }
        if matches!(request, ServiceRequest::Shutdown) {
            // A queued writer would block new status/cancel readers behind a
            // long Copy call. Shutdown is a readiness check, never a drain wait.
            let _guard = self.admission.try_write()
                .map_err(|_| DataFlowError::Busy("shutdown refused: RPC operations still active".into()))?;
            if self.transfers.blocks_shutdown() {return Err(DataFlowError::Busy("shutdown refused: physical transfers still active".into()));}
            if self.global_refs.private_quarantined_pages()!=0 {
                return Err(DataFlowError::Busy("shutdown refused: private physical completion is unconfirmed".into()));
            }
            if self.replicas.deferred_release_counts().1 != 0 {
                return Err(DataFlowError::Busy("shutdown refused: deferred physical releases have quarantined allocations".into()));
            }
            // MM lifetime ends here: idle tmp/weights/cache need no persistence
            // or retirement ceremony. Active RPC/physical IO checks above stay.
            // Surviving MMs invalidate this epoch's Redis descriptors later.
            self.stopping.store(true, Ordering::Release); return Ok(json!({"stopping":true}));
        }
        // A cache miss may hold no global page references while SGLang is
        // preparing its first forward. Request RPCs still identify foreground
        // activity; keep soft watermark DMA quiet across that gap and between
        // streaming page operations. Emergency reclaim remains permitted.
        if matches!(&request,ServiceRequest::CopyIntoRequest {..}|ServiceRequest::PeerSession {..}|ServiceRequest::Transfer {..}|ServiceRequest::Global {..}|ServiceRequest::Tmp {..}|ServiceRequest::HoldSession {..}
            |ServiceRequest::Initialize {..}|ServiceRequest::Copy {..}|ServiceRequest::Read {..}) {
            *self.foreground_quiet_until.lock()=Instant::now()+crate::global_param::limits::TIER_FOREGROUND_QUIET_WINDOW;
        }
        if let ServiceRequest::RetireRegistration {owner,request}=&request {
            // Do not queue a fair writer behind in-flight IO: that would
            // also block later status/cancel readers needed to drain that IO.
            let _guard=self.admission.try_write().map_err(|_|DataFlowError::Busy(
                "registration retirement awaits active RPC completion".into()))?;
            if self.stopping() {return Err(DataFlowError::Stopping);}
            return self.retire_registration(*owner,*request).await;
        }
        if let ServiceRequest::ReconcileModelRegistrations {spec}=&request {
            {
                let _guard=self.admission.read().await;
                if self.stopping() {return Err(DataFlowError::Stopping);}
                if let Some((kept_compatible,active_incompatible_pools))=self.registry.inspect_model_reconciliation(spec) {
                    return Ok(json!({
                        "retired_pools":0,
                        "kept_compatible":kept_compatible,
                        "active_incompatible_pools":active_incompatible_pools,
                    }));
                }
            }
            let _guard=self.admission.try_write().map_err(|_|DataFlowError::Busy(
                "incompatible model retirement awaits active RPC completion".into()))?;
            if self.stopping() {return Err(DataFlowError::Stopping);}
            return self.reconcile_model_registrations(spec.clone()).await;
        }
        if let ServiceRequest::ReleaseModelWorkspace {owner,request,pools,wait_ms,workspace_id}=&request {
            return self.release_model_workspace(*owner,*request,pools.clone(),*wait_ms,workspace_id.as_deref()).await;
        }
        if let ServiceRequest::ModelWorkspace {owner,request,counts,wait_ms,cohort}=&request {
            if self.stopping() {return Err(DataFlowError::Stopping);}
            return self.model_workspace(*owner,*request,counts.clone(),*wait_ms,cohort.clone()).await;
        }
        let _guard = self.admission.read().await;
        if self.stopping() { return Err(DataFlowError::Stopping); }
        if matches!(request, ServiceRequest::Initialize { .. } | ServiceRequest::Copy { .. } | ServiceRequest::Evict { .. })
            && !self.healthy() { return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into())); }
        let store = &self.replicas;
        match request {
            ServiceRequest::PeerSession { request } => {
                self.bind_self_runtime();
                self.dispatch_peer_session(request).await
            }
            ServiceRequest::PoolLoad {pools,models,devices} => {
                if pools.len()>4096 || models.len()>64 || models.iter().any(|(parameter,revision)|parameter.is_empty() || revision.is_empty())
                    || devices.as_ref().is_some_and(|devices|devices.len()>4096) {
                    return Err(DataFlowError::Invalid("load reporting selector bound".into()));
                }
                let devices=devices.map(|devices|devices.into_iter().collect());
                let model_pools=self.registry.model_pools(&models,devices.as_ref());
                let pools=pools.into_iter().chain(model_pools.iter().cloned()).collect::<std::collections::BTreeSet<_>>();
                if pools.len()>4096 {return Err(DataFlowError::Invalid("load reporting pool bound".into()));}
                let mut rows=std::collections::BTreeMap::new();
                let mut group_reclaimable_cache: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
                for name in pools {
                    if rows.contains_key(&name) {continue;}
                    let pool=self.registry.pool(&name)?;
                    let location=self.registry.location(&pool.config);
                    let mut load=self.transport.pool_load(&location,Duration::from_millis(self.config.load_smoothing_ms))?;
                    if pool.domain == super::registry::PoolDomain::Global && load.capacity > 0 {
                        let reclaimable = if let Some(group_name) = &pool.aligned_group {
                            if let Some(&cached) = group_reclaimable_cache.get(group_name) {
                                cached
                            } else {
                                let sampled = self.replicas.advisory_reclaimable_slots(&location, load.capacity);
                                group_reclaimable_cache.insert(group_name.clone(), sampled);
                                sampled
                            }
                        } else {
                            self.replicas.advisory_reclaimable_slots(&location, load.capacity)
                        };
                        load.effective_available = Some(load.available.saturating_add(reclaimable).min(load.capacity));
                    }
                    rows.insert(name,json!({"location":location,"load":load,"load_scope":pool.load_scope}));
                }
                Ok(json!({"endpoint":self.config.endpoint,"epoch":self.epoch,"pools":rows,"model_pools":model_pools}))
            },
            ServiceRequest::AcquireRequestResources {
                owner,
                request,
                name,
                session,
                allocation_wait_ms,
                trace,
                tmp_bytes,
                tmp_tensors,
                global_prepare} => {
                if tmp_tensors.len() > crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {
                    return Err(DataFlowError::Invalid("acquire tmp tensor batch bounds".into()));
                }
                if let Some(need) = tmp_bytes {
                    let available = self.tmp.available_bytes();
                    if need > available {
                        return Err(DataFlowError::Busy("tmp_capacity_pressure".into()));
                    }
                }
                if let Some(name) = &name {
                    if name.is_empty()
                        || name.len() > 1024
                        || name.contains('\0')
                        || trace.as_ref().is_some_and(|context| context.gc_id != *name)
                    {
                        return Err(DataFlowError::Invalid("external request identity".into()));
                    }
                }
                let scope = self.transfers.request_scopes(&[(owner, request)])?.remove(0);
                if let Some(waits) = allocation_wait_ms {
                    scope.set_allocation_wait(waits)?;
                }
                if let Some(session) = session {
                    scope.bind_session(&session)?;
                }
                let mut tmp_results = Vec::with_capacity(tmp_tensors.len());
                for tmp_req in tmp_tensors {
                    let outcome = Box::pin(self.dispatch(ServiceRequest::Tmp { request: tmp_req })).await;
                    match outcome {
                        Ok(value) => tmp_results.push(value),
                        Err(error) => {
                            let _ = self.tmp.release_request(owner, request);
                            return Err(error);
                        }
                    }
                }
                let global_result = match global_prepare {
                    Some(prepare) => match self.prepare_resources(owner, request, prepare).await {
                        Ok(value) => Some(value),
                        Err(error) => {
                            let _ = self.tmp.release_request(owner, request);
                            return Err(error);
                        }
                    },
                    None => None};
                Ok(json!({
                    "request": request,
                    "tmp": tmp_results,
                    "global": global_result}))
            }
            ServiceRequest::PublishRequestResources {
                owner: _owner,
                request: _request,
                tmp_publications,
                global_publications} => {
                if tmp_publications.len() > crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS || global_publications.len() > crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {
                    return Err(DataFlowError::Invalid("publish resource batch bounds".into()));
                }
                let mut tmp_results = Vec::with_capacity(tmp_publications.len());
                for tmp_req in tmp_publications {
                    tmp_results.push(Box::pin(self.dispatch(ServiceRequest::Tmp { request: tmp_req })).await?);
                }
                let mut global_results = Vec::with_capacity(global_publications.len());
                for transfer_req in global_publications {
                    global_results.push(Box::pin(self.dispatch(ServiceRequest::Transfer { request: transfer_req })).await?);
                }
                Ok(json!({
                    "tmp": tmp_results,
                    "global": global_results}))
            }
            ServiceRequest::ReleaseRequestResources {
                owner,
                request,
                snapshot_operations,
                allocation_operations,
                retire_operations,
                release_tmp_names,
                retire_receipt,
                verify_global_integrity,
                release_request,
                child,
                wait_ms} => {
                if snapshot_operations.len() > crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS
                    || allocation_operations.len() > crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS
                    || retire_operations.len() > crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS
                    || release_tmp_names.len() > crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS
                {
                    return Err(DataFlowError::Invalid("release resource batch bounds".into()));
                }
                let retired_ops = if retire_operations.is_empty() {
                    0
                } else {
                    self.transfers.retire_native_operations(owner, request, retire_operations)?
                };
                let snapshots_reclaimed = if snapshot_operations.is_empty() {
                    0
                } else {
                    return Err(DataFlowError::Invalid("history_info has been removed; snapshot_operations must be empty".into()));
                };
                let mut released_allocations = Vec::with_capacity(allocation_operations.len());
                if let Some(wait_ms) = wait_ms {
                    if wait_ms == 0 || wait_ms > 1000 {
                        return Err(DataFlowError::Invalid("allocation release observation duration".into()));
                    }
                    let deadline_at = Instant::now() + std::time::Duration::from_millis(wait_ms);
                    for allocation_operation in allocation_operations {
                        let remaining = deadline_at.saturating_duration_since(Instant::now());
                        if remaining.is_zero() {
                            break;
                        }
                        let mut completion = std::pin::pin!(self.transfers.release_prepared_allocation_and_wait(
                            owner,
                            request,
                            allocation_operation,
                            &self.global_refs,
                            retire_receipt,
                        ));
                        let alarms = omni_native_runtime::io::timer::AlarmGroup::new()?;
                        let mut deadline = std::pin::pin!(alarms.schedule(remaining)?);
                        let released = std::future::poll_fn(|cx| {
                            use std::{future::Future, task::Poll};
                            if let Poll::Ready(result) = completion.as_mut().poll(cx) {
                                return Poll::Ready(result.map(|()| true));
                            }
                            match deadline.as_mut().poll(cx) {
                                Poll::Pending => Poll::Pending,
                                Poll::Ready(Some(())) => Poll::Ready(Ok(false)),
                                Poll::Ready(None) => Poll::Ready(Err(DataFlowError::Stopping))}
                        })
                        .await?;
                        if released {
                            released_allocations.push(allocation_operation);
                        }
                    }
                } else {
                    for allocation_operation in allocation_operations {
                        self.transfers.release_prepared_allocation_with_retire(
                            owner,
                            request,
                            allocation_operation,
                            &self.global_refs,
                            retire_receipt,
                        )?;
                        released_allocations.push(allocation_operation);
                    }
                }
                let tmp_released = if release_tmp_names.is_empty() {
                    0
                } else {
                    self.tmp.release_request_names(owner, request, &release_tmp_names)?
                };
                let request_released = if release_request {
                    self.peer_sessions.release_request_handoffs(owner, request);
                    self.transfers
                        .release_request_verified_async(
                            owner,
                            request,
                            child,
                            verify_global_integrity,
                            crate::global_param::limits::PRELOAD_DELIVERY_DRAIN_TIMEOUT,
                        )
                        .await?
                } else {
                    if verify_global_integrity {
                        self.transfers.wait_request_preloads_delivered(owner, request, crate::global_param::limits::PRELOAD_DELIVERY_DRAIN_TIMEOUT).await?;
                    }
                    false
                };
                Ok(json!({
                    "retired_operations": retired_ops,
                    "snapshots_reclaimed": snapshots_reclaimed,
                    "released_allocations": released_allocations,
                    "tmp_released": tmp_released,
                    "released": request_released}))
            }
            ServiceRequest::InspectPools {pools,max_records}=>{
                if pools.is_empty() || pools.len()>64 || max_records==0 || max_records>65536 {
                    return Err(DataFlowError::Invalid("pool inspection bounds".into()));
                }
                let begin=super::observability::monotonic_ns();let mut rows=std::collections::BTreeMap::new();let mut remaining=max_records;
                for name in pools {
                    if rows.contains_key(&name) {continue;}
                    let pool=self.registry.pool(&name)?;let location=self.registry.location(&pool.config);
                    let observed=self.replicas.inspect_pool_records(&location,remaining).await?;
                    remaining-=observed["records"]["sampled_records"].as_u64().unwrap_or(0) as usize;
                    rows.insert(name,observed);
                }
                Ok(json!({"pools":rows,"session_hosts":self.metadata.inspect_host_scopes(),
                    "begin_monotonic_ns":begin,"end_monotonic_ns":super::observability::monotonic_ns(),"read_only":true}))
            },
            ServiceRequest::AdmissionPressure {pools,recovery_ns,tmp_bytes} => {
                if pools.len()>4096 {return Err(DataFlowError::Invalid("admission pool bound".into()));}
                if recovery_ns==0 {return Err(DataFlowError::Invalid("admission recovery interval".into()));}
                let recovery=std::time::Duration::from_nanos(recovery_ns);
                let locations=self.registry.admission_locations(&pools);
                let mut blocked_set: std::collections::HashSet<Location> = self
                    .transfers
                    .capacity_pressure(&locations, recovery)
                    .into_iter()
                    .collect();
                blocked_set.extend(self.peer_sessions.capacity_pressure(&locations, recovery));
                let blocked: Vec<Location> = blocked_set.into_iter().collect();
                let tmp_available=self.tmp.available_bytes();
                let tmp_blocked=tmp_bytes.is_some_and(|need|need>tmp_available);
                Ok(json!({
                    "blocked":blocked,
                    "tmp_blocked":tmp_blocked,
                    "tmp_available_bytes":tmp_available}))
            },
            ServiceRequest::ObserveTensorProducer {..} | ServiceRequest::ObserveOperations {..} | ServiceRequest::ObserveRequestRelease {..} => Err(DataFlowError::Invalid("observation requires observation socket".into())),
            ServiceRequest::ActivateSession {owner,request,session,service_id,ensure,receipt_only}=>{
                let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
                let subscriber=resource_prepare_activation::activate_session(self,scope,session.clone(),service_id,ensure).await?;
                // Activation-only consumers need the completed mutation receipt,
                // not a second, independently timed routing observation.
                if receipt_only {return Ok(json!({"activated":true}));}
                let routing=self.metadata.session_routing(&session).await?;
                Ok(json!({"primary":routing.hosts.contains(&subscriber),"routing":routing}))
            },
            ServiceRequest::ReleaseSessionCacheProtection {owner,request,session}=>{
                let scope=self.transfers.existing_request_scope(owner,request)?;
                let released=self.metadata.release_request_cache_protection(&session,&scope)?;
                Ok(json!({"released":released}))
            },
            ServiceRequest::SessionService {session}=>Ok(json!(self.metadata.session_routing(&session).await?)),
            ServiceRequest::RetireSessionService {owner,request,session,service_id}=>{
                let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);scope.check()?;
                let subscriber=self.metadata.session_subscribers(&session).await?.into_iter().find(|s|s.endpoint==self.config.endpoint && s.epoch==owner.epoch && s.owner==owner.id && s.request==request)
                    .ok_or_else(||DataFlowError::Stale("service master subscription absent".into()))?;
                self.metadata.retire_session_service(&session,&subscriber,&service_id).await?;
                self.metadata.refresh_session_hosts().await?;
                Ok(json!({"retired":true}))
            },
            ServiceRequest::HoldSession {owner,request,session,role,ipc}=>{
                let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
                let subscriber=crate::global_param::metadata::redis::SessionSubscriber {
                    endpoint:self.config.endpoint.clone(),epoch:owner.epoch,owner:owner.id,request,role,ipc};
                self.metadata.subscribe_request_session(&session,&subscriber,&scope).await?;
                self.metadata.note_session_pages(&session,&scope,&self.replicas,std::iter::empty::<PageIdentity>())?;
                Ok(json!({"held":true}))
            },
            ServiceRequest::Observe {query}=>{
                let dump_stages=query.action=="dump" && crate::diagnostics::enabled();
                let mut value=self.observer.query_with_pending(query,|requests|self.transfers.observation_pending(requests))?;
                if dump_stages {if let Some(object)=value.as_object_mut() {
                    object.insert("native_stage_diagnostics".into(),crate::diagnostics::snapshot());
                }}
                Ok(value)
            },
            ServiceRequest::RegisterManagementPools {owner,request,deployment}=>self.register_management_pools(owner,request,deployment).await,
            ServiceRequest::RegisterManagementMember {owner,request,member,deployment}=> {
                let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
                self.registry.register_management_member(scope,member,deployment)
            },
            ServiceRequest::BindRequestDeployment {owner,request,deployment_id}=>{
                let fence=self.registry.management_fence(&deployment_id)?;
                self.transfers.request_scopes(&[(owner,request)])?.remove(0).bind_admission(fence)?;
                Ok(json!({"bound":true}))
            },
            ServiceRequest::FreezeManagementDeployment {deployment_id}=>self.freeze_management_deployment(&deployment_id).await,
            ServiceRequest::DescribeManagementDeployment {deployment_id}=>self.registry.management_deployment(&deployment_id),
            ServiceRequest::DescribeManagementGroup {group_id}=>self.registry.management_registration(&group_id),
            ServiceRequest::DescribeManagementLayout {layout_id}=>self.metadata.management_layout(&layout_id).await,
            ServiceRequest::DescribeManagementTransfer {source_layout_id,target_layout_id}=>{
                let source=self.metadata.management_layout(&source_layout_id).await?;
                let target=if source_layout_id==target_layout_id {source.clone()} else {self.metadata.management_layout(&target_layout_id).await?};
                crate::service::models::registered_layout::resolve(&self.replicas,source,target).await?.describe()
            },
            ServiceRequest::RegisterModel {owner,request,manifest,domain}=> {
                let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);scope.check()?;
                self.registry.register_model(manifest.clone(),&domain)?;
                self.register_macro_metadata_from_manifest(&manifest);
                self.register_layout_merge_if_complete(&manifest)?;Ok(json!({"registered":true}))
            },
            ServiceRequest::ActivateModel {owner,request,pools}=> {
                let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
                Ok(json!({"active":self.registry.activate_model(scope,pools)?}))
            },
            ServiceRequest::DescribeModelRegistrations {parameter,revision}=>Ok(json!({"models":self.registry.model_registrations(&parameter,&revision)})),
            ServiceRequest::DescribeModels {parameter,revision}=>Ok(json!({"models":self.registry.models(&parameter,&revision)})),
            ServiceRequest::RegisterTierRoutes {owner,request,routes}=> {
                let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);scope.check()?;
                let mut config=self.config.tiering.clone().unwrap_or(super::tiering::TieringConfig {interval_ms:100,routes:vec![],offload_timeout_ms:None});
                config.routes.extend(routes);config.validate()?;
                let policies=config.routes.iter().map(|route| {
                    let resource=self.registry.resource(&route.resource)?;
                    Ok(crate::global_param::transfers::TierPolicy {watermark_enabled:route.watermark_enabled,source:self.registered_replica(&route.source,&resource.layout)?,target:self.registered_replica(&route.target,&resource.layout)?,
                        high_percent:route.high_percent,low_percent:route.low_percent,batch_pages:route.batch_pages})
                }).collect::<Result<Vec<_>>>()?;
                let mut tiers=self.tiers.lock();
                if tiers.is_none() {
                    let created = Arc::new(crate::global_param::transfers::TierMaintenance::new(vec![])?);
                    let timeout_ms = config.offload_timeout_ms.unwrap_or(self.config.offload_timeout_ms);
                    created.set_offload_timeout_ms(timeout_ms)?;
                    *tiers = Some(created);
                    self.transfers.bind_tier_maintenance(tiers.as_ref().unwrap());
                }
                scope.check()?;tiers.as_ref().unwrap().add_policies(policies)?;
                Ok(json!({"registered":true}))
            },
            ServiceRequest::RegisterAlignedGroup {request}=> {
                let scope=self.transfers.request_scopes(&[(request.owner,request.request)])?.remove(0);scope.check()?;
                self.registry.bind_aligned(request.name,request.pools,|locations| {
                    scope.check()?;
                    self.transport.bind_aligned_group(locations)?;
                    self.metadata.register_aligned_pool_group(locations);
                    Ok(())
                })?;Ok(json!({"bound":true}))
            },
            ServiceRequest::NegotiateCapacity {request}=> {
                let scope=self.transfers.request_scopes(&[(request.owner,request.request)])?.remove(0);
                self.capacity.vote(request,scope)
            },
            ServiceRequest::Register {request}=> {
                if request.pools.iter().any(|pool|!pool.ownership.is_local()) {
                    return Err(DataFlowError::Invalid("copy-only backing requires a complete management declaration".into()));
                }
                if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                let scope=self.transfers.request_scopes(&[(request.owner,request.request)])?.remove(0);scope.check()?;
                // Pack aligned multi-component File tiers (>= 2 components sharing
                // an aligned_group, directory, durability and slot count) into one
                // slot-major Block-Outer `PackedFileVolume` so offload/upload turns
                // N tiny component IOs into one contiguous vectored `O_DIRECT` IO
                // and one `fdatasync` per NVMe stripe.
                let mut packed_file_views: HashMap<String, (Arc<crate::memory::PackedFileVolume>, usize)> = HashMap::new();
                {
                    let mut file_groups: HashMap<String, Vec<(String, std::path::PathBuf, crate::memory::FileDurability, usize, usize)>> = HashMap::new();
                    for pool in &request.pools {
                        if let (Some(group), PoolStorage::File { directory, durability, .. }) =
                            (&pool.aligned_group, &pool.config.storage)
                        {
                            if pool.config.slots > 0 && pool.config.page_bytes > 0 {
                                file_groups.entry(group.clone()).or_default().push((
                                    pool.config.name.clone(),
                                    directory.clone(),
                                    *durability,
                                    pool.config.slots,
                                    pool.config.page_bytes,
                                ));
                            }
                        }
                    }
                    for (_, members) in file_groups {
                        if members.len() < 2 {
                            continue;
                        }
                        let (_, ref dir0, dur0, slots0, _) = members[0];
                        let homogeneous = members
                            .iter()
                            .all(|(_, dir, dur, slots, _)| dir == dir0 && *dur == dur0 && *slots == slots0);
                        if !homogeneous {
                            continue;
                        }
                        let dirs = crate::memory::resolve_stripe_directories(dir0);
                        let sizes: Vec<usize> = members.iter().map(|(_, _, _, _, bytes)| *bytes).collect();
                        if let Ok((volume, offsets)) =
                            crate::memory::PackedFileVolume::new(&dirs, slots0, &sizes, dur0)
                        {
                            for ((name, _, _, _, _), offset) in members.into_iter().zip(offsets) {
                                packed_file_views.insert(name, (volume.clone(), offset));
                            }
                        }
                    }
                }
                self.registry.register(&self.config,scope.clone(),request.resources,request.pools,request.capacity_groups,|resource| {let scope=scope.clone();async move {
                    scope.check()?;
                    let identity=super::registry::identity(&resource);
                    if let Some(coverage)=&resource.layout_coverage {
                        let components=coverage.canonical_component_digests()?;
                        self.metadata.extend_complete_model_group(&identity,coverage.validate(&resource)?,&components).await?;
                        self.metadata.extend_complete_model_group(&identity,vec![coverage.canonical_layout_id()?],&components).await?;
                    }
                    else {self.metadata.configure(&identity,vec![resource.layout.clone()],vec![vec![resource.layout.clone()]]).await?;}
                    register_resource_layouts(&self.metadata,&identity,&resource).await?;
                    for (component,spec) in &resource.component_layouts {self.replicas.register_component_layout(resource.layout.clone(),component.clone(),spec.clone())?;}
                    if let Some(coverage)=&resource.layout_coverage {
                        let canonical=coverage.canonical_layout_id()?;
                        for (component,spec) in &coverage.declarations[0].canonical_component_layouts {
                            self.replicas.register_component_layout(canonical.clone(),component.clone(),spec.clone())?;
                        }
                        for declaration in &coverage.declarations {for (component,spec) in &declaration.component_layouts {
                            self.replicas.register_component_layout(declaration.layout.clone(),component.clone(),spec.clone())?;
                        }}
                    }
                    self.metadata.heartbeat(&identity,&self.config.endpoint,self.epoch,self.config.provider_ttl_ms).await
                }},|pool,location| {
                    scope.check()?;
                    let physical=pool.physical_config();
                    #[cfg(not(test))]
                    if let crate::memory::PhysicalPoolConfig::File { ref directory, .. } = physical {
                        if pool.config.page_bytes >= 4096 && self.replicas.tier_cost_tracker().needs_file_probe() {
                            let tracker = self.replicas.tier_cost_tracker().clone();
                            let dir = directory.clone();
                            let _ = omni_native_runtime::io::submit_blocking(move || {
                                tracker.calibrate_local_file_probe(&dir);
                            });
                        }
                    }
                    if let Some((volume, comp_offset)) = packed_file_views.get(&pool.config.name) {
                        self.transport.register_packed_file_pool(
                            location.clone(),
                            pool.config.slots,
                            pool.config.page_bytes,
                            volume.clone(),
                            *comp_offset,
                        )?;
                    } else {
                        self.transport.register_pool(location.clone(),pool.config.slots,pool.config.page_bytes,physical)?;
                    }
                    if pool.config.reserved_prefix_slots!=0 {self.transport.reserve_pool_prefix(&location,pool.config.reserved_prefix_slots)?;}
                    Ok(())
                }).await?;
                Ok(json!({"registered":true}))
            },
            ServiceRequest::AuthorizeManagementCopy {owner,request,allocation_operation,writer_operation}=>{
                let pools=self.transfers.request_copy_pools(owner,request,allocation_operation,writer_operation,self.global_refs.clone())?;
                let (master_endpoint,master_epoch)=self.registry.management_copy_master(&pools)?
                    .ok_or_else(||DataFlowError::Invalid("copy writer has no management registration".into()))?;
                Ok(serde_json::to_value(self.transfers.authorize_request_copy(owner,request,allocation_operation,writer_operation,master_endpoint,master_epoch)?)?)
            },
            ServiceRequest::AuthorizeRequestCopy {owner,request,allocation_operation,writer_operation,master_endpoint,master_epoch} => {
                self.validate_copy_master(owner,request,allocation_operation,writer_operation,&master_endpoint,master_epoch)?;
                Ok(serde_json::to_value(self.transfers.authorize_request_copy(owner,request,allocation_operation,writer_operation,master_endpoint,master_epoch)?)?)
            },
            ServiceRequest::DispatchRequestCopy {provider,request}=>self.dispatch_request_copy(provider,request).await,
            ServiceRequest::CopyIntoRequest {owner,request,operation_id,copy} => self.copy_into_request(owner,request,operation_id,copy),
            ServiceRequest::Transfer {request} => {
                use super::transfers::TransferRequest;
                match request {
                    TransferRequest::SealPublicationLane {owner,request,context,lane,failed}=> {
                        self.transfers.seal_publication_lane(crate::global_param::transfers::PublicationContextRef {owner,request,context},lane,failed)?;
                        Ok(json!({"sealed":true}))
                    },
                    TransferRequest::FinishPublications {owner,request,context,expected,expected_allocations,failed,cancelled}=> {
                        let completion=self.transfers.finish_publications_with_allocation_expectations(crate::global_param::transfers::PublicationContextRef {owner,request,context},expected,expected_allocations,failed,cancelled).await?;
                        self.replicas.clear_staged_sources_for_request(owner, request);
                        if completion.published {
                            let flush_guard = self.replicas.begin_handoff_flush(owner, request);
                            self.metadata.flush_pending_publications().await?;
                            flush_guard.finish_published();
                        }
                        Ok(json!(completion))
                    },
                    TransferRequest::PrepareResources {owner,request,prepare}=>self.prepare_resources(owner,request,prepare).await,
                    TransferRequest::PrepareCheckpointResources {owner,request,prepare,checkpoint}=>self.prepare_checkpoint_resources(owner,request,prepare,checkpoint).await,
                    TransferRequest::SubmitPreload {owner,request,preload_operation,session,target}=> {
                        if !self.healthy() {return Err(DataFlowError::Metadata("preload source heartbeat unconfirmed".into()));}
                        let config=self.config.remote.clone().ok_or_else(||DataFlowError::Invalid("preload requires configured authenticated remote transport".into()))?;
                        let local_bindings=(target.endpoint==self.config.endpoint).then(|| {
                            let runtime=Arc::downgrade(self);
                            Arc::new(move |target:&crate::global_param::transfers::PreloadTarget| {
                                let runtime=runtime.upgrade().ok_or(DataFlowError::Stopping)?;
                                runtime.preload_bindings(target)
                            }) as crate::global_param::transfers::LocalPreloadBindings
                        });
                        Ok(json!({"operations":self.transfers.submit_preload_source_with_local_bindings(owner,request,preload_operation,session,target,self.metadata.clone(),config,local_bindings)?}))
                    },
                    TransferRequest::NotifyStagedPreloadWave {owner,request,stream_id,stage_id,total_stages,commit,abort,mut pages,parameter,revision,schema,components,page_ids,sources,device_ordinal,page_offset,page_valid_tokens}=> {
                        if !self.healthy() {return Err(DataFlowError::Metadata("preload source heartbeat unconfirmed".into()));}
                        if abort {
                            self.replicas.clear_staged_sources_for_request(owner, request);
                        }
                        if pages.is_empty() && !components.is_empty() && !page_ids.is_empty() {
                            let parameter: Arc<str> = parameter.ok_or_else(|| DataFlowError::Invalid("compact staged preload wave requires parameter".into()))?.into();
                            let revision: Arc<str> = revision.ok_or_else(|| DataFlowError::Invalid("compact staged preload wave requires revision".into()))?.into();
                            let schema: Arc<str> = schema.ok_or_else(|| DataFlowError::Invalid("compact staged preload wave requires schema".into()))?.into();
                            pages.reserve(components.len().saturating_mul(page_ids.len()));
                            for component in components {
                                let component: Arc<str> = component.into();
                                for &page_id in &page_ids {
                                    pages.push(crate::global_param::replicas::PageIdentity {
                                        parameter: Arc::clone(&parameter),
                                        revision: Arc::clone(&revision),
                                        schema: Arc::clone(&schema),
                                        component: Arc::clone(&component),
                                        page_id});
                                }
                            }
                        }
                        if !sources.is_empty() && sources.len() != pages.len() {
                            return Err(DataFlowError::Invalid("staged preload wave sources length must match pages".into()));
                        }
                        let mut source_map = std::collections::BTreeMap::new();
                        for (page, rows) in pages.iter().zip(sources.into_iter()) {
                            if !rows.is_empty() {
                                source_map.insert(page.clone(), rows);
                            }
                        }
                        // When a stage wave arrives before terminal publication
                        // without explicit wire source descriptors, resolve the
                        // active private write slots directly from the request's
                        // prepared allocations and register them in the dedicated
                        // pre-publish staged-source table (never in Ready cache).
                        let mut page_indices = std::collections::BTreeMap::new();
                        if source_map.is_empty() && !pages.is_empty() && !abort {
                            let (resolved, resolved_idx) = self.global_refs.export_staged_sources_with_indices_at(owner, request, &pages, device_ordinal, page_offset)?;
                            for (page, rows) in resolved {
                                if !rows.is_empty() {
                                    source_map.insert(page, rows);
                                }
                            }
                            page_indices = resolved_idx;
                        }
                        if page_indices.is_empty() && !pages.is_empty() && !abort {
                            let start_idx = page_offset.unwrap_or(0);
                            let mut per_comp_pos: HashMap<(&str, &str, &str, &str), usize, ahash::RandomState> = HashMap::default();
                            for page in &pages {
                                let cursor = per_comp_pos.entry((
                                    page.parameter.as_ref(),
                                    page.revision.as_ref(),
                                    page.schema.as_ref(),
                                    page.component.as_ref(),
                                )).or_insert(start_idx);
                                page_indices.insert(page.clone(), *cursor as u32);
                                *cursor += 1;
                            }
                        }
                        let delivered=self.transfers.notify_staged_preload_wave_indexed(owner,request,stream_id,stage_id,total_stages,commit,abort,pages,source_map,page_indices,page_valid_tokens)?;
                        Ok(json!({"delivered":delivered}))
                    },
                    TransferRequest::SubmitPreloadBatchSource {owner,request,preload_operation,session,target,receiver,assignment,producer}=> {
                        if !self.healthy() {return Err(DataFlowError::Metadata("preload source heartbeat unconfirmed".into()));}
                        if assignment.source.provider!=self.config.endpoint || assignment.source.epoch!=self.epoch {
                            return Err(DataFlowError::Stale("assigned preload source is not this provider epoch".into()));
                        }
                        let config=self.config.remote.clone().ok_or_else(||DataFlowError::Invalid("preload requires configured authenticated remote transport".into()))?;
                        Ok(json!({"operations":self.transfers.submit_preload_batch_source_proven(owner,request,preload_operation,session,target,receiver,assignment,producer,self.metadata.clone(),config)?}))
                    },
                    TransferRequest::InstallPreloadBatch {owner,request,preload_operation,session,target,members}=> {
                        self.install_preload_batch(owner,request,preload_operation,session,target,members)
                    },
                    TransferRequest::CancelPreload {owner,request,preload_operation}=> {
                        self.transfers.cancel_preload(owner,request,preload_operation)?;
                        Ok(json!({"cancel_requested":true}))
                    },
                    TransferRequest::ReleaseMatchedPages {owner,request,components,page_ids}=> {
                        let stripes: Vec<_> = components.iter().map(|c| c.page_stripe.unwrap_or_default()).collect();
                        let templates = self.prefix_templates(&components, page_ids.len())?;
                        let mut pages = Vec::new();
                        for ((template, key), stripe) in templates.into_iter().zip(stripes) {
                            for (col, &id) in page_ids.iter().enumerate() {
                                if stripe.owns(col) {
                                    let mut page = template.clone();
                                    page.page_id = id;
                                    pages.push((page, key.clone()));
                                }
                            }
                        }
                        let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
                        let mut released=0;
                        for batch in pages.chunks(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS) {released+=self.global_refs.release_batch(&scope,batch)?;}
                        self.metadata.release_published_cache_protection(&scope,pages.iter().map(|(page,_)|page))?;
                        Ok(json!({"released":released}))
                    },
                    TransferRequest::SubmitPrefixMatch {owner,request,operation_id,components,page_ids,page_size,tail_valid_tokens,require_complete,opportunistic_no_wait}=> {
                        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
                        let started=Instant::now();
                        let component_count=components.len();let page_count=page_ids.len();
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        let has_stripe = components.iter().any(|c| c.page_stripe.is_some_and(|s| !s.is_full()));
                        let stripes = has_stripe.then(|| components.iter().map(|c| c.page_stripe.unwrap_or_default()).collect::<Vec<_>>());
                        let templates=self.prefix_templates(&components,page_ids.len())?;
                        let mapped=started.elapsed();
                        let tail_partial = page_size.zip(tail_valid_tokens).filter(|&(ps, vt)| ps > 0 && vt > 0 && vt < ps);
                        let operations=self.transfers.submit_prefix_match_compact_striped_with_policy(owner,request,operation_id,
                            templates,stripes,page_ids,tail_partial,require_complete,opportunistic_no_wait,self.global_refs.clone(),self.metadata.clone(),self.materializer.clone())?;
                        if trace {eprintln!("[ttft.v2.prefix.submit] request={request} components={component_count} pages={page_count} map_ms={:.3} schedule_ms={:.3}",
                            mapped.as_secs_f64()*1000.0,(started.elapsed()-mapped).as_secs_f64()*1000.0);}
                        Ok(json!({"operations":operations}))
                    },
                    TransferRequest::ReleaseNativeReaders {owner,request,operations,wait_ms}=> {
                        if wait_ms==0 || wait_ms>1000 {return Err(DataFlowError::Invalid("reader release observation duration".into()));}
                        let mut completion=std::pin::pin!(self.transfers.release_native_readers_and_wait(owner,request,&operations));
                        let alarms=omni_native_runtime::io::timer::AlarmGroup::new()?;
                        let mut deadline=std::pin::pin!(alarms.schedule(std::time::Duration::from_millis(wait_ms))?);
                        let released=std::future::poll_fn(|cx| {
                            use std::{future::Future,task::Poll};
                            if let Poll::Ready(result)=completion.as_mut().poll(cx) {return Poll::Ready(result.map(|()|true));}
                            match deadline.as_mut().poll(cx) {
                                Poll::Pending=>Poll::Pending,
                                Poll::Ready(Some(()))=>Poll::Ready(Ok(false)),
                                Poll::Ready(None)=>Poll::Ready(Err(DataFlowError::Stopping))}
                        }).await?;
                        Ok(json!({"released":released}))
                    }
                    TransferRequest::PrivateNativeProducerRetired {owner,request,producer_operation}=> {
                        Ok(json!({"retired":self.transfers.private_native_producer_retired(owner,request,producer_operation)?}))
                    },
                    TransferRequest::RetireNativeOperations {owner,request,operations}=> {
                        let (reclaimed, published_batch) = self.transfers.retire_native_operations_with_publication_flag(owner, request, operations)?;
                        if published_batch {
                            let flush_guard = self.replicas.begin_handoff_flush(owner, request);
                            self.metadata.flush_pending_publications().await?;
                            flush_guard.finish_published();
                        }
                        Ok(json!({"reclaimed":reclaimed}))
                    },
                    TransferRequest::RegisterServing {owner,request,declaration}=>self.transfers.register_serving(owner,request,declaration),
                    TransferRequest::CancelServingComputation {owner,request,operation_id}=>{self.transfers.cancel_serving_computation(owner,request,operation_id)?;Ok(json!({"cancelled":true}))},
                    TransferRequest::SubmitServingComputation {owner,request,operation_id,plan}=>serde_json::to_value(self.transfers.submit_serving_computation(owner,request,operation_id,plan)?).map_err(Into::into),
                    TransferRequest::ServingComputationPhase {worker,owner,request,operation_id,participant,phase,complete,unknown}=>self.transfers.serving_computation_phase(worker,owner,request,operation_id,participant,phase,complete,unknown),
                    TransferRequest::AdmitServingOperation {owner,request,operation_id,binding}=>self.transfers.admit_serving_operation(owner,request,operation_id,binding),
                    TransferRequest::WaitServingDrained {owner,request,epoch,update_operation}=>self.transfers.wait_serving_drained(owner,request,epoch,update_operation).await,
                    TransferRequest::BindServingParticipants {owner,request,workers}=>self.transfers.bind_serving_participants(owner,request,workers),
                    TransferRequest::AbortUnsubmittedServingOperation {owner,request,operation_id,binding}=>self.transfers.abort_unsubmitted_serving_operation(owner,request,operation_id,binding),
                    TransferRequest::ServingStatus {owner,request}=>self.transfers.serving_status(owner,request),
                    TransferRequest::BeginServingDrain {owner,request,epoch,update_operation}=>self.transfers.begin_serving_drain(owner,request,epoch,update_operation),
                    TransferRequest::AbortServingDrain {owner,request,epoch,update_operation}=>self.transfers.abort_serving_drain(owner,request,epoch,update_operation),
TransferRequest::CancelResourcePreparation {owner,request,receipt_operation,identity}=> {
    let disposition=if let Some(identity)=identity {
        self.transfers.cancel_preparation_identity_and_wait(owner,request,receipt_operation,&identity,&self.global_refs).await?
    }else {
        self.transfers.cancel_resource_preparation_and_wait(owner,request,receipt_operation,&self.global_refs).await?;
        crate::global_param::transfers::PreparationCancellation::Drained
    };
    Ok(json!({"drained":disposition==crate::global_param::transfers::PreparationCancellation::Drained,"disposition":disposition}))

},
                    TransferRequest::ReleasePreparedAllocation {owner,request,allocation_operation,retire_receipt,wait_ms}=> {
                        if let Some(wait_ms)=wait_ms {
                            if wait_ms==0 || wait_ms>1000 {return Err(DataFlowError::Invalid("allocation release observation duration".into()));}
                            let mut completion=std::pin::pin!(self.transfers.release_prepared_allocation_and_wait(
                                owner,request,allocation_operation,&self.global_refs,retire_receipt));
                            let alarms=omni_native_runtime::io::timer::AlarmGroup::new()?;
                            let mut deadline=std::pin::pin!(alarms.schedule(std::time::Duration::from_millis(wait_ms))?);
                            let released=std::future::poll_fn(|cx| {
                                use std::{future::Future,task::Poll};
                                if let Poll::Ready(result)=completion.as_mut().poll(cx) {return Poll::Ready(result.map(|()|true));}
                                match deadline.as_mut().poll(cx) {
                                    Poll::Pending=>Poll::Pending,
                                    Poll::Ready(Some(()))=>Poll::Ready(Ok(false)),
                                    Poll::Ready(None)=>Poll::Ready(Err(DataFlowError::Stopping))}
                            }).await?;
                            Ok(json!({"released":released}))
                        } else {
                            self.transfers.release_prepared_allocation_with_retire(owner,request,allocation_operation,&self.global_refs,retire_receipt)?;
                            Ok(json!({"released":true}))
                        }
                    },
                    TransferRequest::ReleasePreparedResources {owner,request,snapshot_operations,allocation_operations,retire_receipt,wait_ms}=> {
                        if snapshot_operations.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS || allocation_operations.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {
                            return Err(DataFlowError::Invalid("prepared resource release batch bounds".into()));
                        }
                        let snapshots_reclaimed=if snapshot_operations.is_empty() {0} else {
                            return Err(DataFlowError::Invalid("history_info has been removed; snapshot_operations must be empty".into()));
                        };
                        let mut released_allocations=Vec::with_capacity(allocation_operations.len());
                        if let Some(wait_ms)=wait_ms {
                            if wait_ms==0 || wait_ms>1000 {return Err(DataFlowError::Invalid("allocation release observation duration".into()));}
                            let deadline_at=Instant::now()+std::time::Duration::from_millis(wait_ms);
                            for allocation_operation in allocation_operations {
                                let remaining=deadline_at.saturating_duration_since(Instant::now());
                                if remaining.is_zero() {break;}
                                let mut completion=std::pin::pin!(self.transfers.release_prepared_allocation_and_wait(
                                    owner,request,allocation_operation,&self.global_refs,retire_receipt));
                                let alarms=omni_native_runtime::io::timer::AlarmGroup::new()?;
                                let mut deadline=std::pin::pin!(alarms.schedule(remaining)?);
                                let released=std::future::poll_fn(|cx| {
                                    use std::{future::Future,task::Poll};
                                    if let Poll::Ready(result)=completion.as_mut().poll(cx) {return Poll::Ready(result.map(|()|true));}
                                    match deadline.as_mut().poll(cx) {
                                        Poll::Pending=>Poll::Pending,
                                        Poll::Ready(Some(()))=>Poll::Ready(Ok(false)),
                                        Poll::Ready(None)=>Poll::Ready(Err(DataFlowError::Stopping))}
                                }).await?;
                                if released {released_allocations.push(allocation_operation);}
                            }
                        } else {
                            for allocation_operation in allocation_operations {
                                self.transfers.release_prepared_allocation_with_retire(
                                    owner,request,allocation_operation,&self.global_refs,retire_receipt)?;
                                released_allocations.push(allocation_operation);
                            }
                        }
                        Ok(json!({"snapshots_reclaimed":snapshots_reclaimed,"released_allocations":released_allocations}))
                    },
                    TransferRequest::SubmitPoolMappings {owner,request,mappings}=>{
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
                        if mappings.is_empty() || mappings.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {return Err(DataFlowError::Invalid("pool mapping batch".into()));}
                        let locations=mappings.into_iter().map(|item| {
                            self.registry.mapping_location(&scope,&item.pool).map(|location|(item.operation,location))
                        }).collect::<Result<Vec<_>>>()?;
                        Ok(json!({"operations":self.transfers.submit_pool_mappings(owner,request,locations)?}))
                    },
                    TransferRequest::RegisterCheckpointStaging {owner,request,stream,declaration}=>self.transfers.register_checkpoint_staging(owner,request,stream,declaration),
                    TransferRequest::AcquireCheckpointStaging {owner,request,stream,participant,end}=>self.transfers.acquire_checkpoint_staging(owner,request,stream,participant,end).await,
                    TransferRequest::CompleteCheckpointStaging {owner,request,stream,participant,end,hashes}=>self.transfers.complete_checkpoint_staging(owner,request,stream,participant,end,hashes),
                    TransferRequest::AuthorizeCheckpointStaging {owner,request,stream,accepted_end,hashes_start,hashes}=>self.transfers.authorize_checkpoint_staging_range(owner,request,stream,accepted_end,hashes_start,hashes),
                    TransferRequest::NextCheckpointStaging {owner,request,stream}=>self.transfers.next_checkpoint_staging(owner,request,stream).await,
                    TransferRequest::ReleaseCheckpointStaging {owner,request,stream,end}=>self.transfers.release_checkpoint_staging(owner,request,stream,end),
                    TransferRequest::CloseCheckpointStaging {owner,request,stream,accepted_end,abort}=>self.transfers.close_checkpoint_staging(owner,request,stream,accepted_end,abort),
                    TransferRequest::FinishCheckpointWriter {owner,request,parameter,name,chain}=>{
                        self.metadata.finish_checkpoint_writer(&self.transfers,owner,request,&parameter,&name,&chain).await?;
                        Ok(json!({"finished":true}))
                    },
                    TransferRequest::SubmitCheckpointPublication {owner,request,publication_operation,cleanup_operation,parameter,name,chain,expected,captured,data,producer_operations,predecessor,hash_ids,boundary_macro_page_ids}=>{
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        Ok(json!({"operations":self.metadata.submit_checkpoint_publication(&self.transfers,owner,request,
                            publication_operation,cleanup_operation,&parameter,&name,&chain,expected,captured,data,
                            producer_operations,predecessor,hash_ids,boundary_macro_page_ids)?}))
                    },
                    TransferRequest::SubmitCheckpointMaterialization {owner,request,read_operation,receipt_operation,operations,fields}=>{
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        self.submit_checkpoint_materialization(owner,request,read_operation,receipt_operation,operations,fields)
                    },
                    TransferRequest::SubmitCheckpointRead {owner,request,read_operation,cleanup_operation,parameter,name,chain,max_end,members,other,hash_ids,endpoint}=>{
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        Ok(json!({"operations":self.metadata.submit_checkpoint_read_constrained(&self.transfers,owner,request,
                            read_operation,cleanup_operation,&parameter,&name,&chain,max_end,members,other,hash_ids,endpoint)?}))
                    },
                    TransferRequest::SubmitNativeReader {owner,request,reader_operation,pages}=>{
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        let pages=pages.into_iter().map(|p| {let (page,layout)=self.page(&p.resource,&p.component,p.page_id)?;
                            Ok((page,self.replica(&p.pool,&layout)?))}).collect::<Result<Vec<_>>>()?;
                        Ok(json!({"operations":self.transfers.submit_native_reader(owner,request,reader_operation,pages,self.global_refs.clone())?}))
                    },
                    TransferRequest::CloseOwner {owner} => {self.transfers.close_owner(owner)?;Ok(json!({"closed":true}))},
                    TransferRequest::PollRequest {owner,request,operation_id,operation_ids,native_completion} => {
                        if operation_id.is_some() && operation_ids.is_some() {return Err(DataFlowError::Invalid("conflicting operation poll selectors".into()));}
                        let selected=operation_id.as_ref().map(std::slice::from_ref).or(operation_ids.as_deref());
                        Ok(json!({"operations":self.transfers.poll_request_projection(owner,request,selected,native_completion)?}))
                    },
                    TransferRequest::BeginRequestChildren {owner,parent,children} => {
                        self.transfers.begin_request_children(owner,parent,&children)?;
                        Ok(json!({"requests":children.iter().map(|(id,_)|*id).collect::<Vec<_>>()}))
                    },
                    TransferRequest::BeginRequestChildBatch {owner,parent,batch,children,lifecycle} => {
                        match lifecycle {
                            crate::global_param::transfers::ChildBatchLifecycle::Persistent=>self.transfers.begin_request_child_batch(owner,parent,batch,&children)?,
                            crate::global_param::transfers::ChildBatchLifecycle::Ephemeral=>self.transfers.begin_ephemeral_child_batch(owner,parent,batch,&children)?}
                        Ok(json!({"batch":batch,"requests":children.iter().map(|(id,_)|*id).collect::<Vec<_>>(),"lifecycle":lifecycle}))
                    },
                    TransferRequest::InterruptRequestCapacityWaits {owner,request} => {
                        self.transfers.interrupt_request_capacity_waits(owner,request)?;
                        Ok(json!({"capacity_waits_interrupted":true}))
                    },
                    TransferRequest::CancelRequest {owner,request} => self.end_native_request(owner,request,false,None),
                    TransferRequest::ReleaseRequest {owner,request,child,verify_global_integrity} => {
                        self.peer_sessions.release_request_handoffs(owner, request);
                        let released = self.transfers.release_request_verified_async(
                            owner,
                            request,
                            child,
                            verify_global_integrity,
                            Duration::from_secs(25),
                        ).await?;
                        Ok(json!({"released": released}))
                    },
                    TransferRequest::BeginRequest {owner,request,name,session,trace,allocation_wait_ms} => {
                        if let Some(name)=&name {
                            if name.is_empty() || name.len()>1024 || name.contains('\0')
                                || trace.as_ref().is_some_and(|context|context.gc_id!=*name) {
                                return Err(DataFlowError::Invalid("external request identity".into()));
                            }
                        }
                        let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
                        if let Some(waits)=allocation_wait_ms {scope.set_allocation_wait(waits)?;}
                        if let Some(session)=session {scope.bind_session(&session)?;}
                        Ok(json!({"request":request}))
                    },
                    TransferRequest::SubmitReshard {owner,request,operation_id,sources,targets}=> {
                        let resolve=|items:Vec<super::global::PageItem>|items.into_iter().map(|item| {
                            let (page,layout)=self.page(&item.resource,&item.component,item.page_id)?;
                            Ok((page,self.replica(&item.pool,&layout)?))
                        }).collect::<Result<Vec<_>>>();
                        let plan=crate::global_param::replicas::ReshardRequest {sources:resolve(sources)?,targets:resolve(targets)?};
                        Ok(json!({"operations":self.transfers.submit_reshard(owner,request,operation_id,plan)?}))
                    },
                    TransferRequest::SubmitRequest {owner,request,items} => {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        if items.is_empty() || items.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {return Err(DataFlowError::Invalid("request batch must have 1..256 items".into()));}
                        let plans=items.into_iter().map(|item| Ok((item.operation,self.transfer_plan(item.transfer)?)))
                            .collect::<Result<Vec<_>>>()?;
                        Ok(json!({"operations":self.transfers.submit_request(owner,request,plans)?}))
                    },
                    TransferRequest::SubmitAllocation {owner,request,items} => {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        if items.is_empty() || items.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {return Err(DataFlowError::Invalid("request batch must have 1..256 items".into()));}
                        let pools=items.iter().map(|item|item.target.clone()).collect::<Vec<_>>();
                        self.bind_management_allocation(owner,request,&pools)?;
                        let plans=items.into_iter().map(|item|self.allocation_plan(item)).collect::<Result<Vec<_>>>()?;
                        Ok(json!({"operations":self.transfers.submit_allocation_request(owner,request,plans,self.global_refs.clone())?}))
                    },
                    TransferRequest::SubmitAllocationGroups {owner,request,items} => {
                        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
                        let started=Instant::now();
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        if items.is_empty() || items.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {return Err(DataFlowError::Invalid("request batch must have 1..256 items".into()));}
                        let plans=items.into_iter().map(|item|self.allocation_group(owner,request,item)).collect::<Result<Vec<_>>>()?;
                        let mapped=started.elapsed();
                        let operations=self.transfers.submit_allocation_groups(owner,request,plans,self.global_refs.clone())?;
                        if trace {eprintln!("[ttft.v2.kv.allocation.submit] request={request} map_ms={:.3} schedule_ms={:.3}",
                            mapped.as_secs_f64()*1000.0,(started.elapsed()-mapped).as_secs_f64()*1000.0);}
                        Ok(json!({"operations":operations}))
                    },
                    TransferRequest::SealNativeRangesForTransfer {owner,request,producer_operation}=> {
                        self.transfers.seal_native_ranges_for_transfer(owner,request,producer_operation)?;
                        Ok(json!({"sealed":true}))
                    },
                    TransferRequest::SubmitFrozenRemoteSourceV1 {owner,request,operation_id,producer_operation,selections,allow_device}=> {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        if self.config.remote.is_none() {return Err(DataFlowError::Invalid("frozen source requires native remote transport".into()));}
                        if selections.is_empty() || selections.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS
                            || selections.iter().map(|s|s.index).collect::<std::collections::HashSet<_>>().len()!=selections.len() {
                            return Err(DataFlowError::Invalid("frozen source selection bounds/duplicates".into()));
                        }
                        let indices=selections.iter().map(|selection|selection.index).collect::<Vec<_>>();
                        let (allocation_operation,source)=self.transfers.prepare_frozen_remote_source(owner,request,producer_operation,&indices)?;
                        let rows=source.rows().map(super::remote::FrozenRangeDescriptor::from).collect::<Vec<_>>();
                        let components=selections.iter().zip(&rows).map(|(selection,row)|self.registry.frozen_component(&selection.binding,row))
                            .collect::<Result<Vec<_>>>()?;
                        let selector=super::remote::FrozenRemoteSelector {owner,request,operation:operation_id,ranges:rows,components:Some(components)};
                        let staging=self.config.remote.as_ref().and_then(|remote|remote.staging_pool.as_ref())
                            .map(|name|self.registry.pool(name).map(|pool|self.registry.location(&pool.config))).transpose()?;
                        self.transfers.submit_prepared_remote_source(owner,request,operation_id,allocation_operation,
                            Some(producer_operation),source,self.metadata.clone(),staging,allow_device)?;
                        Ok(serde_json::to_value(selector)?)
                    },
                    TransferRequest::SubmitRetainedRemoteSourceV1 {owner,request,operation_id,allocation_operation,selections,allow_device}=> {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        if self.config.remote.is_none() {return Err(DataFlowError::Invalid("retained source requires native remote transport".into()));}
                        if selections.is_empty() || selections.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {
                            return Err(DataFlowError::Invalid("retained source selection bound".into()));
                        }
                        let ranks=selections.iter().map(|s|crate::global_param::request_refs::RankSelection {
                            participant:s.participant,branch:s.branch,indices:vec![s.index]}).collect::<Vec<_>>();
                        let source=self.transfers.prepare_retained_remote_source(owner,request,allocation_operation,&ranks,self.global_refs.clone())?;
                        let rows=source.rows().map(super::remote::FrozenRangeDescriptor::from).collect::<Vec<_>>();
                        let components=selections.iter().zip(&rows).map(|(selection,row)|self.registry.frozen_component(&selection.binding,row))
                            .collect::<Result<Vec<_>>>()?;
                        let selector=super::remote::FrozenRemoteSelector {owner,request,operation:operation_id,ranges:rows,components:Some(components)};
                        let staging=self.config.remote.as_ref().and_then(|remote|remote.staging_pool.as_ref())
                            .map(|name|self.registry.pool(name).map(|pool|self.registry.location(&pool.config))).transpose()?;
                        self.transfers.submit_prepared_remote_source(owner,request,operation_id,allocation_operation,
                            None,source,self.metadata.clone(),staging,allow_device)?;
                        Ok(serde_json::to_value(selector)?)
                    },
                    TransferRequest::WaitFrozenRemoteSourceV1 {owner,request,operation_id,timeout_ms}=> {
                        if timeout_ms==0 || timeout_ms>60000 {return Err(DataFlowError::Invalid("frozen source readiness timeout".into()));}
                        self.transfers.wait_remote_source(owner,request,operation_id,Duration::from_millis(timeout_ms)).await?;
                        Ok(json!({"ready":true}))
                    },
                    TransferRequest::SubmitNativeProducer {owner,request,producer_operation,allocation_operation,ranks,pages,request_staging,serving,publication_context} => {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        let pages=self.producer_pages(pages)?;
                        let plan=crate::global_param::transfers::ProducerPlan {allocation_operation,ranks,pages};
                        let operations=if let Some(context)=publication_context {
                            self.transfers.submit_context_native_producer(owner,request,producer_operation,plan,self.global_refs.clone(),request_staging,serving,context)?
                        }else if serving.is_some() {
                            return Err(DataFlowError::Invalid("native serving binding requires publication context".into()));
                        }else if request_staging {
                            self.transfers.submit_native_staged_producer(owner,request,producer_operation,plan,self.global_refs.clone())?
                        }else{self.transfers.submit_native_producer(owner,request,producer_operation,plan,self.global_refs.clone())?};
                        Ok(json!({"operations":operations}))
                    },
                    TransferRequest::SubmitRequestWriterV2 {owner,request,producer_operation,allocation_operation,ranks,request_staging,publication_delegate}=> {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        let plan=crate::global_param::transfers::ProducerPlan {allocation_operation,ranks,pages:vec![]};
                        let operations=self.transfers.submit_delegated_request_writer(owner,request,producer_operation,plan,self.global_refs.clone(),request_staging,publication_delegate)?;
                        let participants=self.transfers.producer_participants(owner,request,producer_operation)?;
                        Ok(json!({"operations":operations,"participants":participants,"publication_delegate":publication_delegate}))
                    },
                    TransferRequest::RequestWriterDelegateV1 {owner,request,producer_operation}=> {
                        Ok(json!({"publication_delegate":self.transfers.request_writer_delegate(owner,request,producer_operation)?}))
                    },
                    TransferRequest::SubmitPublicationFenceV1 {owner,request,producer_operation,allocation_operation,parent_operation,ranks,request_staging,joined_completion,serving,publication_context}=> {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        let plan=crate::global_param::transfers::ProducerPlan {allocation_operation,ranks,pages:vec![]};
                        let operations=self.transfers.submit_publication_fence_with_context(owner,request,producer_operation,parent_operation,plan,self.global_refs.clone(),request_staging,joined_completion,serving,publication_context)?;
                        if joined_completion {
                            let participants=self.transfers.producer_participants(owner,request,producer_operation)?;
                            Ok(json!({"operations":operations,"participants":participants}))
                        } else {Ok(json!({"operations":operations}))}
                    },
                    TransferRequest::ValidatePublicationFenceV1 {owner,request,allocation_operation,parent_operation,child_operation,participants}=> {
                        self.transfers.validate_publication_fence(owner,request,allocation_operation,parent_operation,child_operation,&participants)?;
                        Ok(json!({"validated":true}))
                    },
                    TransferRequest::SealNativeProducer {owner,request,producer_operation,pages,indices,retire_private}=> {
                        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1")) && !pages.is_empty();
                        let started=Instant::now();
                        let pages=self.producer_pages(pages)?;
                        let resolved=Instant::now();
                        let count=pages.len();
                        if let Some(indices)=indices {self.transfers.seal_native_producer_subset(owner,request,producer_operation,pages,indices)?;}
                        else {self.transfers.seal_native_producer(owner,request,producer_operation,pages)?;}
                        let retired=if retire_private && count==0 {
                            match self.transfers.retire_native_operations(owner,request,vec![producer_operation]) {
                                Ok(_)=>true,
                                Err(DataFlowError::Busy(_))=>false,
                                Err(error)=>return Err(error)}
                        } else {
                            false
                        };
                        if trace {
                            let finished=Instant::now();
                            eprintln!("[ttft.v2.producer.seal] request={} pages={} resolve_ms={:.3} scheduler_ms={:.3} total_ms={:.3}",
                                request,count,resolved.duration_since(started).as_secs_f64()*1000.0,
                                finished.duration_since(resolved).as_secs_f64()*1000.0,
                                finished.duration_since(started).as_secs_f64()*1000.0);
                        }
                        Ok(json!({"sealed":true,"retired":retired}))
                    },
                    TransferRequest::SubmitContextPublication {owner,request,context,lane,allocation_operation,group_operation,selections,pages,page_set,actual_start,actual_end,freeze,local_only_pages}=> {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        let pages=match (pages.is_empty(),page_set) {
                            (true,Some(set))=>self.producer_page_set(set)?,
                            (_,None)=>self.producer_pages(pages)?,
                            (false,Some(_))=>return Err(DataFlowError::Invalid("context publication accepts either pages or page_set".into()))};
                        let operations=self.transfers.submit_context_publication_scoped(crate::global_param::transfers::PublicationContextRef {owner,request,context},lane,allocation_operation,group_operation,selections,pages,actual_start,actual_end,freeze,local_only_pages)?;
                        Ok(json!({"operations":operations,"group_operation":group_operation}))
                    },
                    TransferRequest::CollectNativeProducers {owner,request,group_operation,allocation_operation,producer_operations}=> {
                        Ok(json!({"operations":self.transfers.collect_native_producers(owner,request,group_operation,allocation_operation,producer_operations)?}))
                    },
                    TransferRequest::SealNativeProducerBatch {owner,request,items,admissions}=> {
                        self.admit_and_seal_producers(owner,request,items,admissions)?;
                        Ok(json!({"sealed":true}))
                    },
                    TransferRequest::Submit {resource,component,page_id,source,target,kind,retire_source,queue_timeout_ms} => {
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        let token=self.transfers.submit(self.transfer_plan(super::transfers::TransferItem {
                            resource,component,page_id,source,target,kind,retire_source,queue_timeout_ms })?)?;
                        Ok(json!({"token":token}))
                    },
                    TransferRequest::SubmitBatch {items}=>{
                        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
                        if items.is_empty() || items.len()>crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS {return Err(DataFlowError::Invalid("transfer batch must have 1..256 items".into()));}
                        let plans=items.into_iter().map(|item| self.transfer_plan(item)).collect::<Result<Vec<_>>>()?;
                        Ok(json!({"tokens":self.transfers.submit_batch(plans)?}))
                    },
                    TransferRequest::StatusBatch {tokens}=>Ok(json!({"statuses":self.transfers.status_batch(&tokens)?})),
                    TransferRequest::CancelBatch {tokens}=>Ok(json!({"statuses":self.transfers.cancel_batch(&tokens)?})),
                    TransferRequest::ForgetBatch {tokens}=>{self.transfers.forget_batch(&tokens)?;Ok(json!({"forgotten":true}))},
                    TransferRequest::Status {token}=>Ok(serde_json::to_value(self.transfers.status(token)?)?),
                    TransferRequest::Cancel {token}=>Ok(json!({"cancelled":self.transfers.cancel(token)?})),
                    TransferRequest::Forget {token}=>{self.transfers.forget(token)?;Ok(json!({"forgotten":true}))}}
            },
            ServiceRequest::Tmp { request } => {
                if matches!(&request,super::tmp::TmpRequest::RemoteCopyTensors {..}) {
                    let config=self.config.remote.as_ref().ok_or_else(||DataFlowError::Invalid("remote tensor transport is not configured".into()))?;
                    super::tmp::dispatch_remote(&self.tmp,&self.transfers,request,|p|self.tensor_arena(p,"tmp"),config,self.peer_allowlist.as_deref(),self.tensor_staging_arena()?)
                }else{super::tmp::dispatch_registered(&self.tmp,&self.transfers,request,|p|self.tensor_arena(p,"tmp"))}
            },
            ServiceRequest::Global { request } => super::global::dispatch(&self.global_refs,&self.transfers,
                request,self.config.max_frame_bytes,|item| {
                    let (page,layout)=self.page(&item.resource,&item.component,item.page_id)?;
                    Ok((page,self.replica(&item.pool,&layout)?))
                }).await,
            ServiceRequest::CpuWeight { request } => super::weights::dispatch_registered(&self.weights,&self.transfers,request,|p|self.tensor_arena(p,"weight")),
            ServiceRequest::Initialize { resource, component, page_id, pool, bytes } => {
                let (page, layout) = self.page(&resource, &component, page_id)?;
                let lease = store.initialize(&page, &self.replica(&pool, &layout)?, &bytes).await?;
                Ok(serde_json::to_value(lease.allocation())?)
            }
            ServiceRequest::Copy { resource, component, page_id, source, target } => {
                let (page, layout) = self.page(&resource, &component, page_id)?;
                let allocation = self.transfers.copy(TransferPlan {page,source:self.replica(&source,&layout)?,target:self.replica(&target,&layout)?,
                    kind:TransferKind::Demand,retire_source:false,queue_timeout:None}).await?;
                Ok(serde_json::to_value(allocation)?)
            }
            ServiceRequest::Read { resource, component, page_id, pool } => {
                let (page, layout) = self.page(&resource, &component, page_id)?;
                let lease=store.acquire(&page, &self.replica(&pool, &layout)?)?;
                if lease.allocation().bytes > self.config.max_frame_bytes.saturating_sub(128)/4 {
                    return Err(DataFlowError::Invalid("page exceeds RPC read frame; use native tensor mapping".into()));
                }
                Ok(json!({"bytes": lease.read_owned().await?}))
            }
            ServiceRequest::Evict { resource, component, page_id, pool, layout: explicit_layout } => {
                let (page, default_layout) = self.page(&resource, &component, page_id)?;
                let layout = match explicit_layout {
                    Some(value) if !value.is_empty() && value.len() <= 512 => value,
                    Some(_) => return Err(DataFlowError::Invalid("evict layout bound".into())),
                    None => default_layout,
                };
                store.evict(&page, &self.registered_replica(&pool, &layout)?).await?; Ok(json!({"evicted":true}))
            }
            ServiceRequest::Snapshot { resource, component, page_id } => {
                let (page, _) = self.page(&resource, &component, page_id)?; Ok(serde_json::to_value(store.snapshot(&page)?)?)
            }
            _ => unreachable!("health/shutdown handled before admission")}
    }
}
impl ServiceRuntime {
    pub async fn shutdown_background(self:&Arc<Self>)->Result<()> {
        let sweeper=self.peer_sweeper.lock().take();
        if let Some(task)=&sweeper { task.stop(); }
        let peer_drain=self.shutdown_all_peer_sessions().await;
        let sweeper_res=if let Some(task)=sweeper { task.shutdown().await } else { Ok(()) };
        self.cleanup.stop();
        if let Some(gc) = &self.external_kv_gc_task { gc.stop(); }
        if let Some(demote) = &self.tmp_demotion_task { demote.stop(); }
        if let Some(ext) = self.replicas.external_kv() { ext.shutdown(); }
        self.transfers.stop();
        // Provider leases remain live throughout physical drain. Stopping the
        // heartbeat first could let another MM expire still-exposed replicas.
        let physical=self.transfers.shutdown().await;
        let cleanup=self.cleanup.shutdown().await;
        let gc = if let Some(gc) = &self.external_kv_gc_task { gc.shutdown().await } else { Ok(()) };
        let demote = if let Some(demote) = &self.tmp_demotion_task { demote.shutdown().await } else { Ok(()) };
        // Quarantine is a failed drain, not physical completion. A caller may
        // inspect/retry this error while retaining the runtime: keep provider
        // leases live until actual drain or destruction of the daemon owner.
        physical?;
        while self.metadata.sync_session_updates().await? {}
        let heartbeat=self.heartbeat_task.shutdown().await;
        peer_drain.and(sweeper_res).and(cleanup).and(gc).and(demote).and(heartbeat)
    }
}
impl Drop for ServiceRuntime {
    fn drop(&mut self) {
        if let Some(task)=self.peer_sweeper.get_mut().as_ref() { task.stop(); }
        self.heartbeat_task.stop();
        if let Some(gc) = &self.external_kv_gc_task { gc.stop(); }
        if let Some(demote) = &self.tmp_demotion_task { demote.stop(); }
    }
}

/// Group ranks sharing the same `PageStripe` for cold-tier policy registration:
/// 1. Ranks sharing a single physical aligned slot group (e.g. SGLang Prefill
///    CP=2 where two identical MLA ranks share one 54-pool aligned group) remain
///    together in one `LayoutMergePolicy` group so `TierMaintenance` never emits
///    duplicate target copies for the same aligned group.
/// 2. Ranks in disjoint aligned slot groups (e.g. redundant KVP/QCP replicas on
///    distinct GPUs or nodes) partition by exact per-component token-page
///    `LayoutSpec` signature into independent replica rounds.
fn partition_stripe_replica_groups(
    replicas: &ReplicaStore,
    sources: Vec<Vec<(String, ReplicaKey)>>,
) -> Vec<Vec<Vec<(String, ReplicaKey)>>> {
    let mut aligned_clusters: std::collections::BTreeMap<crate::memory::Location, Vec<Vec<(String, ReplicaKey)>>> =
        std::collections::BTreeMap::new();
    for rank_group in sources {
        let Some((_, first_key)) = rank_group.first() else {
            continue;
        };
        let anchor = replicas
            .aligned_locations(&first_key.location)
            .ok()
            .and_then(|locs| locs.into_iter().min())
            .unwrap_or_else(|| first_key.location.clone());
        aligned_clusters.entry(anchor).or_default().push(rank_group);
    }
    let mut candidate_groups: Vec<Vec<Vec<(String, ReplicaKey)>>> = Vec::new();
    let mut disjoint_singletons: Vec<Vec<(String, ReplicaKey)>> = Vec::new();
    for mut cluster in aligned_clusters.into_values() {
        if cluster.len() > 1 {
            candidate_groups.push(cluster);
        } else if let Some(single) = cluster.pop() {
            disjoint_singletons.push(single);
        }
    }
    let mut replica_rounds: Vec<Vec<Vec<(String, ReplicaKey)>>> = Vec::new();
    let mut seen_signature_counts: std::collections::HashMap<Vec<u8>, usize> =
        std::collections::HashMap::new();
    for rank_group in disjoint_singletons {
        let mut sig_components = std::collections::BTreeMap::new();
        for (comp, src_key) in &rank_group {
            if let Ok(spec) = replicas.component_layout(&src_key.layout, comp) {
                sig_components.insert(comp.as_str(), spec);
            }
        }
        let sig = serde_json::to_vec(&sig_components).unwrap_or_default();
        let round_idx = *seen_signature_counts
            .entry(sig)
            .and_modify(|count| *count += 1)
            .or_insert(0);
        if round_idx == replica_rounds.len() {
            replica_rounds.push(Vec::new());
        }
        replica_rounds[round_idx].push(rank_group);
    }
    candidate_groups.extend(replica_rounds);
    candidate_groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        global_param::local_transport::LocalTransport,
        memory::{Location, StorageMedium},
    };

    #[test]
    fn partition_stripe_groups_keeps_shared_aligned_mla_ranks_together_and_splits_disjoint_replicas() {
        let transport = Arc::new(LocalTransport::default());
        let mk_loc = |name: &str, _dev: u32| Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: name.into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let r0_l0 = mk_loc("cp_r0_l0", 0);
        let r0_l1 = mk_loc("cp_r0_l1", 0);
        let r1_l0 = mk_loc("cp_r1_l0", 1);
        let r1_l1 = mk_loc("cp_r1_l1", 1);
        for l in [&r0_l0, &r0_l1, &r1_l0, &r1_l1] {
            transport.register_location(l.clone(), 4, 8).unwrap();
        }
        // Case 1: Prefill CP=2 shared aligned slot group across rank 0 & rank 1.
        transport
            .bind_aligned_group(&[r0_l0.clone(), r0_l1.clone(), r1_l0.clone(), r1_l1.clone()])
            .unwrap();
        let store = ReplicaStore::new(transport.clone());
        let rk = |l: &Location| ReplicaKey { layout: "mla".into(), location: l.clone() };
        let shared_groups = partition_stripe_replica_groups(
            &store,
            vec![
                vec![("l0".into(), rk(&r0_l0)), ("l1".into(), rk(&r0_l1))],
                vec![("l0".into(), rk(&r1_l0)), ("l1".into(), rk(&r1_l1))],
            ],
        );
        assert_eq!(shared_groups.len(), 1, "shared aligned group must stay in one merge policy");
        assert_eq!(shared_groups[0].len(), 2);

        // Case 2: Disjoint aligned groups (e.g. redundant KVP replicas on distinct GPUs/nodes).
        let k0_l0 = mk_loc("kvp_r0_l0", 0);
        let k0_l1 = mk_loc("kvp_r0_l1", 0);
        let k1_l0 = mk_loc("kvp_r1_l0", 1);
        let k1_l1 = mk_loc("kvp_r1_l1", 1);
        for l in [&k0_l0, &k0_l1, &k1_l0, &k1_l1] {
            transport.register_location(l.clone(), 4, 8).unwrap();
        }
        transport.bind_aligned_group(&[k0_l0.clone(), k0_l1.clone()]).unwrap();
        transport.bind_aligned_group(&[k1_l0.clone(), k1_l1.clone()]).unwrap();
        let disjoint_groups = partition_stripe_replica_groups(
            &store,
            vec![
                vec![("l0".into(), rk(&k0_l0)), ("l1".into(), rk(&k0_l1))],
                vec![("l0".into(), rk(&k1_l0)), ("l1".into(), rk(&k1_l1))],
            ],
        );
        assert_eq!(disjoint_groups.len(), 2, "disjoint redundant replicas must split into independent routes");
        assert_eq!(disjoint_groups[0].len(), 1);
        assert_eq!(disjoint_groups[1].len(), 1);
    }
}
