//! External names resolve only after explicit admission. Cancel fences the
//! local name but retains its ID for native-grant cleanup. Late callbacks cannot
//! silently open a new scope. No socket IO is performed under this index lock.
use super::RpcClient;
use crate::global_param::transfers::ChildBatchLifecycle;
use crate::types::{DataFlowError,Result};
use serde_json::{json,Value};
type RequestKey=(String,Option<String>);
pub struct EarlyKvPrefetchEntry {
    pub request_id: u64,
    pub operation: u64,
    pub page_size: usize,
    pub total_tokens: usize,
    pub page_ids: Vec<u64>,
    pub config: super::sequence::NativeKvConfig,
}
/// Holds an already-completed early KV prefetch's local L1 read pins under the
/// graph-call request while a distinct residency request (e.g. `session_hold`
/// Turn 1) acquires its own local L1 pins via `resource_prepare`.
pub struct EarlyKvPrefetchWarmGuard {
    entry: EarlyKvPrefetchEntry,
    matched_pages: usize,
}
pub(super) struct NamedRequest {publication_owner:Option<std::sync::Arc<super::publication_owner::NativePublicationOwner>>,id:u64,ready:bool,closing:bool,pending:bool,cancelled:bool,release_started:bool,release_submitted:bool,children:Vec<RequestKey>,children_sealed:bool,ephemeral_child_high:Option<u64>,ephemeral_parent:Option<(RequestKey,u64)>,child_batches:std::collections::BTreeMap<u64,Vec<(u64,String,String)>>,preloads:std::sync::Arc<omni_native_runtime::io::AsyncMutex<std::collections::HashMap<String,std::result::Result<(),String>>>>,peer_subscribers:std::sync::Arc<omni_native_runtime::io::AsyncMutex<std::collections::HashSet<String>>>,early_kv_prefetch:Option<EarlyKvPrefetchEntry>}
fn remove_family(requests:&mut std::collections::HashMap<RequestKey,NamedRequest>,key:&RequestKey,id:u64) {
    if requests.get(key).is_some_and(|entry|entry.id==id) {
        let entry=requests.remove(key).unwrap();
        for child in entry.children {requests.remove(&child);}
        if let Some((parent,batch))=entry.ephemeral_parent {
            let live=requests.get(&parent).and_then(|p|p.child_batches.get(&batch)).is_some_and(|children|
                children.iter().any(|(child_id,name,session)|requests.get(&(name.clone(),Some(session.clone()))).is_some_and(|child|child.id==*child_id)));
            if let Some(parent)=requests.get_mut(&parent) {
                parent.children.retain(|child|child!=key);
                if !live {parent.child_batches.remove(&batch);}
            }
        }
    }
}
fn key(name:&str,session:Option<&str>)->Result<(String,Option<String>)> {
    if name.is_empty() || name.len()>1024 || name.contains('\0') || session.is_some_and(|s|s.is_empty() || s.len()>1024 || s.contains('\0')) {
        return Err(DataFlowError::Invalid("external request identity".into()));
    }
    Ok((name.into(),session.map(str::to_owned)))
}
/// Validate the complete routing projection before admitting any remote IO.
/// This is a destination list, not the allocator's source roster. Duplicate
/// routes and parameters share one authenticated destination; distinct
/// placements remain distinct targets. Payload/layout preparation stays in the
/// canonical receiver path for every selected parameter.
fn preload_subscriber_targets(subscribers:&Value,model:&str,revision:&str,local_endpoint:&str)
    ->Result<Vec<(String,crate::global_param::transfers::PreloadTarget)>> {
    use crate::global_param::transfers::{PreloadDirection,PreloadPlacement,PreloadTarget};
    let mut groups=std::collections::BTreeMap::<String,PreloadTarget>::new();
    let subscribers=subscribers.as_object().ok_or_else(||DataFlowError::Invalid("preload subscriber map".into()))?;
    for (parameter,endpoints) in subscribers {
        for endpoint in endpoints.as_array().ok_or_else(||DataFlowError::Invalid("preload subscriber list".into()))? {
            let Some(mm)=endpoint.get("memory_manager").filter(|v|!v.is_null()) else {continue};
            let port=mm.get("port").and_then(Value::as_u64).filter(|p|*p>0 && *p<=65535)
                .ok_or_else(||DataFlowError::Invalid("preload MM port".into()))?;
            let ip=mm.get("ip").and_then(Value::as_str).ok_or_else(||DataFlowError::Invalid("preload MM address".into()))?
                .parse::<std::net::IpAddr>().map_err(|_|DataFlowError::Invalid("preload MM IP".into()))?;
            let placement:PreloadPlacement=serde_json::from_value(endpoint.get("preload_placement").cloned().unwrap_or_else(||json!("highest")))?;
            let direction:PreloadDirection=match endpoint.get("preload_direction") {
                Some(value)=>serde_json::from_value(value.clone())?,
                None=>if placement==PreloadPlacement::BelowL1 {PreloadDirection::Reverse} else {PreloadDirection::Peer},
            };
            let target=PreloadTarget {role:endpoint.get("role").and_then(Value::as_str).ok_or_else(||DataFlowError::Invalid("preload subscriber role".into()))?.into(),
                endpoint:std::net::SocketAddr::new(ip,port as u16).to_string(),parameters:vec![format!("{model}:{parameter}")],revision:revision.into(),placement,direction};
            target.validate()?;
            if !local_endpoint.is_empty() && target.endpoint==local_endpoint && target.placement==PreloadPlacement::Highest {
                continue;
            }
            let destination=serde_json::to_string(&(&target.role,&target.endpoint,&target.revision,target.placement,target.direction))?;
            if let Some(group)=groups.get_mut(&destination) {
                if !group.parameters.contains(&target.parameters[0]) {group.parameters.extend(target.parameters);}
            } else {
                if groups.len()>=4096 {return Err(DataFlowError::Exhausted("request preload targets".into()));}
                groups.insert(destination,target);
            }
        }
    }
    let mut targets=Vec::new();
    for mut group in groups.into_values() {
        group.parameters.sort_unstable();group.parameters.dedup();
        // Preserve the protocol's per-target metadata bound, including graphs
        // with more than 64 parameters. No target is mutated after admission.
        for parameters in group.parameters.chunks(64) {
            let target=PreloadTarget {parameters:parameters.to_vec(),..group.clone()};
            target.validate()?;
            if targets.len()>=4096 {return Err(DataFlowError::Exhausted("request preload targets".into()));}
            targets.push((serde_json::to_string(&target)?,target));
        }
    }
    Ok(targets)
}

fn peer_subscriber_groups(
    subscribers: &Value,
    model: &str,
    revision: &str,
    local_endpoint: &str,
) -> Result<Vec<(String, Vec<crate::global_param::peer_session::PeerParticipant>, Vec<String>)>> {
    use crate::global_param::peer_session::PeerParticipant;
    use crate::global_param::transfers::{PreloadDirection, PreloadPlacement};
    let subscribers = subscribers
        .as_object()
        .ok_or_else(|| DataFlowError::Invalid("peer subscriber map".into()))?;
    let mut out = Vec::new();
    for (parameter, endpoints) in subscribers {
        let mut peers: Vec<PeerParticipant> = Vec::new();
        let mut foreground_roles: Vec<String> = Vec::new();
        for endpoint in endpoints
            .as_array()
            .ok_or_else(|| DataFlowError::Invalid("peer subscriber list".into()))?
        {
            let Some(mm) = endpoint.get("memory_manager").filter(|v| !v.is_null()) else {
                continue;
            };
            let port = mm
                .get("port")
                .and_then(Value::as_u64)
                .filter(|p| *p > 0 && *p <= 65535)
                .ok_or_else(|| DataFlowError::Invalid("peer subscriber MM port".into()))?;
            let ip = mm
                .get("ip")
                .and_then(Value::as_str)
                .ok_or_else(|| DataFlowError::Invalid("peer subscriber MM address".into()))?
                .parse::<std::net::IpAddr>()
                .map_err(|_| DataFlowError::Invalid("peer subscriber MM IP".into()))?;
            let role = endpoint
                .get("role")
                .and_then(Value::as_str)
                .ok_or_else(|| DataFlowError::Invalid("peer subscriber role".into()))?;
            let placement: PreloadPlacement = serde_json::from_value(
                endpoint.get("preload_placement").cloned().unwrap_or_else(|| json!("highest")),
            )?;
            let direction: PreloadDirection = match endpoint.get("preload_direction") {
                Some(value) => serde_json::from_value(value.clone())?,
                None => if placement == PreloadPlacement::BelowL1 { PreloadDirection::Reverse } else { PreloadDirection::Peer },
            };
            let is_foreground = placement == PreloadPlacement::Highest && direction != PreloadDirection::Reverse;
            if is_foreground && !role.is_empty() && !foreground_roles.iter().any(|existing| existing == role) {
                foreground_roles.push(role.to_owned());
            }
            let resolved_endpoint = std::net::SocketAddr::new(ip, port as u16).to_string();
            let full_parameter = format!("{model}:{parameter}");
            let candidate = PeerParticipant {
                role: role.to_owned(),
                endpoint: resolved_endpoint,
                domain_key: String::new(),
                peer_epoch: 0,
                parameter: Some(full_parameter.clone()),
                revision: Some(revision.to_owned()),
            };
            candidate.validate()?;
            if !peers.iter().any(|existing| {
                existing.role == candidate.role && existing.endpoint == candidate.endpoint
            }) {
                peers.push(candidate);
            }
        }
        let _ = local_endpoint;
        if !peers.is_empty() {
            out.push((format!("{model}:{parameter}"), peers, foreground_roles));
        }
    }
    Ok(out)
}
impl RpcClient {
/// Bind a fixed, complete registered roster to the original named request.
/// The caller supplies all aliases before any first preparation, not only
/// the alias whose branch happens to allocate first.
pub fn publication_owner(self:&std::sync::Arc<Self>,name:&str,session:Option<&str>,request:u64,kv:Vec<crate::service::models::NativeKvConfig>)
    ->Result<std::sync::Arc<super::publication_owner::NativePublicationOwner>> {
    let mut requests=self.requests.lock();
    let entry=requests.get_mut(&key(name,session)?).filter(|entry|entry.id==request)
        .ok_or_else(||DataFlowError::Stale("publication requires original named request".into()))?;
    if !entry.ready || entry.closing || entry.cancelled || entry.pending {
        return Err(DataFlowError::Stale("publication request admission is closed".into()));
    }
    if let Some(owner)=&entry.publication_owner {
        owner.validate_roster(&kv)?;
        return Ok(owner.clone());
    }
    let owner=super::publication_owner::NativePublicationOwner::new(self.clone(),request,kv)?;
    entry.publication_owner=Some(owner.clone());Ok(owner)
}
/// Observation remains available during original request cleanup.
pub fn existing_publication_owner(&self,name:&str,session:Option<&str>,request:u64)->Result<Option<std::sync::Arc<super::publication_owner::NativePublicationOwner>>> {
    Ok(self.requests.lock().get(&key(name,session)?).filter(|entry|entry.id==request).and_then(|entry|entry.publication_owner.clone()))
}

    pub async fn register_and_preload_named_subscribers(
        self: &std::sync::Arc<Self>,
        name: &str,
        session: &str,
        model: &str,
        revision: &str,
        local_endpoint: &str,
        subscribers: Value,
        enable_preload: bool,
    ) -> Result<Value> {
        if enable_preload {
            self.preload_named_subscribers(name, session, model, revision, local_endpoint, subscribers.clone())
                .await?;
        }
        self.register_named_peer_subscribers(name, session, model, revision, local_endpoint, subscribers)
            .await?;
        Ok(Value::Null)
    }

    /// Startup-only registration of local DP KV bindings so inbound diamond
    /// arrival frames can submit non-blocking opportunistic `submit_prefix_match`
    /// work under the exact existing `(owner, request_id)` without introducing a
    /// second resource or lifecycle authority.
    pub fn register_early_kv_prefetch_bindings(
        &self,
        bindings: std::collections::HashMap<u32, (super::sequence::NativeKvConfig, usize)>,
    ) {
        let mut guard = self.early_kv_prefetch_bindings.lock();
        guard.extend(bindings);
    }

    /// Non-blocking opportunistic prefix match submission triggered at inbound
    /// frame arrival before diamond `activate_by_count` joins fire. Submits the
    /// MM `submit_prefix_match` RPC with `opportunistic_no_wait: true` and
    /// returns immediately without awaiting transfer completion.
    pub async fn submit_early_kv_prefetch_async(
        self: &std::sync::Arc<Self>,
        name: &str,
        session: &str,
        dp_rank: u32,
        page_size: usize,
        total_tokens: usize,
        page_ids: Vec<u64>,
    ) -> Result<Value> {
        if self.is_resident_session_active(session) {
            return Ok(Value::Null);
        }
        if page_size == 0 || total_tokens == 0 || page_ids.is_empty() {
            return Ok(Value::Null);
        }
        let bound = self.early_kv_prefetch_bindings.lock().get(&dp_rank).cloned();
        let Some((config, bound_page_size)) = bound else {
            return Ok(Value::Null);
        };
        if bound_page_size != page_size || config.is_opaque() || config.content_lookahead != 0 {
            return Ok(Value::Null);
        }
        let req_key = key(name, Some(session))?;
        let request_id = {
            let requests = self.requests.lock();
            match requests.get(&req_key) {
                Some(entry) if entry.cancelled => return Err(DataFlowError::Cancelled),
                Some(entry) if entry.ready && !entry.closing => {
                    if entry.early_kv_prefetch.is_some() {
                        return Ok(Value::Null);
                    }
                    entry.id
                }
                _ => return Ok(Value::Null),
            }
        };
        let components = super::kv_sequence::build_prefix_match_components(&config)?;
        let operation = self.next_operation_id(request_id)?;
        let mut req = json!({
            "operation": "submit_prefix_match",
            "owner": self.owner()?,
            "request": request_id,
            "operation_id": operation,
            "components": components,
            "page_ids": page_ids,
            "opportunistic_no_wait": true,
        });
        let rem = total_tokens % page_size;
        if rem > 0 && page_ids.len() == total_tokens.div_ceil(page_size) {
            req["page_size"] = json!(page_size);
            req["tail_valid_tokens"] = json!(rem);
        }
        self.call_async(json!({"method": "transfer", "request": req})).await?;
        let entry_record = EarlyKvPrefetchEntry {
            request_id,
            operation,
            page_size,
            total_tokens,
            page_ids,
            config,
        };
        let stored = {
            let mut requests = self.requests.lock();
            match requests.get_mut(&req_key) {
                Some(entry)
                    if entry.id == request_id
                        && entry.ready
                        && !entry.closing
                        && !entry.cancelled
                        && entry.early_kv_prefetch.is_none() =>
                {
                    entry.early_kv_prefetch = Some(entry_record);
                    None
                }
                _ => Some(entry_record),
            }
        };
        if let Some(unused) = stored {
            let _ = self.discard_early_kv_prefetch_entry_async(unused).await;
        }
        Ok(Value::Null)
    }

    async fn discard_early_kv_prefetch_entry_async(
        self: &std::sync::Arc<Self>,
        entry: EarlyKvPrefetchEntry,
    ) {
        let Ok(owner) = self.owner() else {
            return;
        };
        if let Ok(result) =
            super::operations::wait_async(self, owner, entry.request_id, entry.operation).await
        {
            if result["state"] == "prefix_matched" && result["cancel_requested"] != true {
                if let Some(matched) = result["pages"]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0 && n <= entry.page_ids.len())
                {
                    let _ = super::kv_sequence::release_all_matched_pages_async(
                        self,
                        entry.request_id,
                        &entry.config,
                        &entry.page_ids[..matched],
                    )
                    .await;
                }
            }
        }
        let _ = self
            .call_async(json!({
                "method": "transfer",
                "request": {
                    "operation": "retire_native_operations",
                    "owner": owner,
                    "request": entry.request_id,
                    "operations": [entry.operation],
                }
            }))
            .await;
    }

    /// Cleanly discard any pending early KV prefetch attached to `(name, session)`
    /// when the execution path cannot adopt it (e.g. `session_hold` or `peer_mode`).
    pub async fn discard_early_kv_prefetch_async(
        self: &std::sync::Arc<Self>,
        name: &str,
        session: &str,
    ) {
        let Ok(req_key) = key(name, Some(session)) else {
            return;
        };
        let taken = self
            .requests
            .lock()
            .get_mut(&req_key)
            .and_then(|entry| entry.early_kv_prefetch.take());
        if let Some(entry) = taken {
            self.discard_early_kv_prefetch_entry_async(entry).await;
        }
    }

    /// Adopt an in-flight or already completed opportunistic early KV prefetch
    /// operation when its request identity, KV config, page size, total length,
    /// and page IDs match the assembled prompt exactly. Otherwise discards it
    /// cleanly without leaking read pins and returns `Ok(None)`.
    #[allow(clippy::too_many_arguments)]
    pub async fn adopt_or_discard_early_kv_prefetch_async(
        self: &std::sync::Arc<Self>,
        name: &str,
        session: &str,
        allocation_request: u64,
        expected_config: &super::sequence::NativeKvConfig,
        expected_page_size: usize,
        expected_page_ids: &[u64],
        expected_total_len: usize,
        expected_kv_end: usize,
    ) -> Result<Option<u64>> {
        let req_key = key(name, Some(session))?;
        let taken = self
            .requests
            .lock()
            .get_mut(&req_key)
            .and_then(|entry| entry.early_kv_prefetch.take());
        let Some(entry) = taken else {
            return Ok(None);
        };
        let matches_exactly = entry.request_id == allocation_request
            && entry.page_size == expected_page_size
            && entry.total_tokens == expected_total_len
            && expected_kv_end == expected_total_len
            && entry.page_ids == expected_page_ids
            && &entry.config == expected_config;
        if !matches_exactly {
            self.discard_early_kv_prefetch_entry_async(entry).await;
            return Ok(None);
        }
        let owner = self.owner()?;
        match super::operations::wait_async(self, owner, entry.request_id, entry.operation).await {
            Ok(result) if result["state"] == "prefix_matched" && result["cancel_requested"] != true => {
                Ok(Some(entry.operation))
            }
            Ok(result) if result["cancel_requested"] == true => Err(DataFlowError::Cancelled),
            Err(DataFlowError::Cancelled) => Err(DataFlowError::Cancelled),
            Ok(_) | Err(_) => {
                let _ = self
                    .call_async(json!({
                        "method": "transfer",
                        "request": {
                            "operation": "retire_native_operations",
                            "owner": owner,
                            "request": entry.request_id,
                            "operations": [entry.operation],
                        }
                    }))
                    .await;
                Ok(None)
            }
        }
    }

    /// Wait for an in-flight opportunistic early KV prefetch submitted under the
    /// graph-call request to finish materializing and pinning matched pages into
    /// local GPU L1 so a distinct residency request (e.g. `session_hold` Turn 1)
    /// can run `resource_prepare` against already-warm pinned local L1 replicas.
    /// The returned guard keeps those pins alive until the caller invokes
    /// `release_early_kv_prefetch_warm_l1_async` after `resource_prepare` returns.
    #[allow(clippy::too_many_arguments)]
    pub async fn wait_or_discard_early_kv_prefetch_for_warm_l1_async(
        self: &std::sync::Arc<Self>,
        name: &str,
        session: &str,
        expected_config: &super::sequence::NativeKvConfig,
        expected_page_size: usize,
        expected_page_ids: &[u64],
        expected_total_len: usize,
        expected_kv_end: usize,
    ) -> Result<Option<EarlyKvPrefetchWarmGuard>> {
        let req_key = key(name, Some(session))?;
        let taken = self
            .requests
            .lock()
            .get_mut(&req_key)
            .and_then(|entry| entry.early_kv_prefetch.take());
        let Some(entry) = taken else {
            return Ok(None);
        };
        let matches_content = entry.page_size == expected_page_size
            && entry.total_tokens == expected_total_len
            && expected_kv_end == expected_total_len
            && entry.page_ids == expected_page_ids
            && &entry.config == expected_config;
        if !matches_content {
            self.discard_early_kv_prefetch_entry_async(entry).await;
            return Ok(None);
        }
        let owner = self.owner()?;
        match super::operations::wait_async(self, owner, entry.request_id, entry.operation).await {
            Ok(result) if result["state"] == "prefix_matched" && result["cancel_requested"] != true => {
                let matched_pages = result["pages"]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .unwrap_or(0)
                    .min(entry.page_ids.len());
                if matched_pages > 0 {
                    Ok(Some(EarlyKvPrefetchWarmGuard {
                        entry,
                        matched_pages,
                    }))
                } else {
                    let _ = self
                        .call_async(json!({
                            "method": "transfer",
                            "request": {
                                "operation": "retire_native_operations",
                                "owner": owner,
                                "request": entry.request_id,
                                "operations": [entry.operation],
                            }
                        }))
                        .await;
                    Ok(None)
                }
            }
            Ok(result) if result["cancel_requested"] == true => Err(DataFlowError::Cancelled),
            Err(DataFlowError::Cancelled) => Err(DataFlowError::Cancelled),
            Ok(_) | Err(_) => {
                let _ = self
                    .call_async(json!({
                        "method": "transfer",
                        "request": {
                            "operation": "retire_native_operations",
                            "owner": owner,
                            "request": entry.request_id,
                            "operations": [entry.operation],
                        }
                    }))
                    .await;
                Ok(None)
            }
        }
    }

    /// Release the graph-call request's temporary L1 pins and retire the early
    /// KV prefetch operation after a distinct residency request has finished its
    /// `resource_prepare` handoff.
    pub async fn release_early_kv_prefetch_warm_l1_async(
        self: &std::sync::Arc<Self>,
        guard: EarlyKvPrefetchWarmGuard,
    ) {
        let Ok(owner) = self.owner() else {
            return;
        };
        if guard.matched_pages > 0 {
            let _ = super::kv_sequence::release_all_matched_pages_async(
                self,
                guard.entry.request_id,
                &guard.entry.config,
                &guard.entry.page_ids[..guard.matched_pages],
            )
            .await;
        }
        let _ = self
            .call_async(json!({
                "method": "transfer",
                "request": {
                    "operation": "retire_native_operations",
                    "owner": owner,
                    "request": guard.entry.request_id,
                    "operations": [guard.entry.operation],
                }
            }))
            .await;
    }

    pub async fn register_named_peer_subscribers(
        self: &std::sync::Arc<Self>,
        name: &str,
        session: &str,
        model: &str,
        revision: &str,
        local_endpoint: &str,
        subscribers: Value,
    ) -> Result<Value> {
        let request = self.resolve_named_request(name, Some(session))?;
        let groups = peer_subscriber_groups(&subscribers, model, revision, local_endpoint)?;
        if groups.is_empty() {
            if !self.routing_announced.load(std::sync::atomic::Ordering::Acquire) {
                if self.register_peer_subscribers_with_handoff_async(
                    request,
                    session.to_owned(),
                    "__routing__".to_owned(),
                    "0".to_owned(),
                    Vec::new(),
                    Vec::new(),
                ).await.is_ok() {
                    self.routing_announced.store(true, std::sync::atomic::Ordering::Release);
                }
            }
            return Ok(Value::Null);
        }
        let registered = {
            let requests = self.requests.lock();
            requests
                .get(&key(name, Some(session))?)
                .filter(|entry| entry.ready && !entry.closing)
                .ok_or_else(|| DataFlowError::Stale("peer subscriber request closed".into()))?
                .peer_subscribers
                .clone()
        };
        let mut registered = registered.lock().await;
        self.routing_announced.store(true, std::sync::atomic::Ordering::Release);
        for (parameter, peers, foreground_roles) in groups {
            let identity = serde_json::to_string(&(&parameter, revision, &peers, &foreground_roles))?;
            if registered.contains(&identity) {
                continue;
            }
            self.register_peer_subscribers_with_handoff_async(
                request,
                session.to_owned(),
                parameter,
                revision.to_owned(),
                peers,
                foreground_roles,
            )
            .await?;
            registered.insert(identity);
        }
        Ok(Value::Null)
    }

    pub async fn preload_named_subscribers(self:&std::sync::Arc<Self>,name:&str,session:&str,model:&str,revision:&str,local_endpoint:&str,subscribers:Value)->Result<Value> {
        let request=self.resolve_named_request(name,Some(session))?;
        let validate_request=|| {
            if self.resolve_named_request(name,Some(session))?!=request {
                return Err(DataFlowError::Stale("preload request generation changed".into()));
            }
            Ok(())
        };
        let targets=preload_subscriber_targets(&subscribers,model,revision,local_endpoint)?;
        static DIAGNOSTICS:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        if *DIAGNOSTICS.get_or_init(||std::env::var("OMNI_FLOW_NATIVE_IO_DIAGNOSTICS").is_ok_and(|value|value=="1")) {
            eprintln!("[native.io.preload.targets] request={} source={} targets={}",request,self.endpoint()?,
                serde_json::to_string(&targets.iter().map(|(_,target)|target).collect::<Vec<_>>())?);
        }
        let preloads={
            let requests=self.requests.lock();
            requests.get(&key(name,Some(session))?).filter(|e|e.ready && !e.closing)
                .ok_or_else(||DataFlowError::Stale("preload request closed".into()))?.preloads.clone()
        };
        // Join the original request's admission result. Validate cached errors
        // and the cumulative bound before submitting any new destination.
        let mut preloads=preloads.lock().await;
        validate_request()?;
        let mut missing=0;
        for (identity,_) in &targets {
            match preloads.get(identity) {
                Some(result)=>{result.as_ref().map_err(|e|DataFlowError::Transfer(e.clone()))?;},
                None=>missing+=1,
            }
        }
        if preloads.len()+missing>4096 {return Err(DataFlowError::Exhausted("request preload targets".into()));}
        let targets=targets.into_iter().filter(|(identity,_)|!preloads.contains_key(identity)).collect::<Vec<_>>();
        for (identity,_) in &targets {
            // Register the complete destination set before the first await.
            // The original request, including uncertain admissions, remains
            // responsible for physical retirement.
            preloads.insert(identity.clone(),Err("preload admission outcome unconfirmed".into()));
        }
        let Some(limit)=std::num::NonZeroUsize::new(targets.len()) else {return Ok(Value::Null)};
        let cancelling=std::sync::atomic::AtomicBool::new(false);
        let results=omni_native_runtime::task::collect_bounded(targets.into_iter().map(|(identity,target)| {
            let cancelling=&cancelling;let validate_request=&validate_request;
            async move {
                let result=async {
                    validate_request()?;
                    super::preload::NativePreload::new_async(self.clone(),session.into(),request,target).await.map(|_|())
                }.await;
                let cancellation=if result.is_err() && !cancelling.swap(true,std::sync::atomic::Ordering::AcqRel) {
                    // Signal the original generation on the control lane
                    // before joining sibling submission ACKs. Do not free
                    // grants here: canonical cleanup still owns their fence.
                    self.cancel_named_generation_async(name,Some(session),Some(request)).await.err()
                } else {None};
                (identity,result,cancellation)
            }
        }),limit).await;
        let mut failure=None;let mut cancellation_failure=None;
        for (identity,result,cancellation) in results {
            if cancellation.is_some() {cancellation_failure=cancellation;}
            preloads.insert(identity,result.as_ref().map(|_|()).map_err(ToString::to_string));
            if let Err(error)=result {
                // An admission failure must not be hidden by a sibling that
                // only observed the resulting request cancellation.
                if failure.is_none() || matches!(failure,Some(DataFlowError::Cancelled)) {failure=Some(error);}
            }
        }
        if let Some(cancel)=cancellation_failure {
            return Err(DataFlowError::Transfer(format!("{}; preload cancellation unconfirmed: {cancel}",
                failure.as_ref().map(ToString::to_string).unwrap_or_default())));
        }
        if let Some(error)=failure {return Err(error);}
        validate_request()?;
        Ok(Value::Null)
    }

    /// Dispatch one completed production stage (layer group) to active forward
    /// highest-tier preload subscriptions on the local MM daemon. Reverse and
    /// peer subscribers ignore staged waves and wait for normal one-shot
    /// post-publish preload.
    pub async fn notify_staged_preload_wave_async(
        &self,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        commit: bool,
        abort: bool,
        pages: &[crate::global_param::replicas::PageIdentity],
        sources: &[Vec<crate::global_param::metadata::redis::PublishedReplica>],
    ) -> Result<usize> {
        let owner = self.owner()?;
        let response = self
            .call_async(json!({
                "method": "transfer",
                "request": {
                    "operation": "notify_staged_preload_wave",
                    "owner": owner,
                    "request": request,
                    "stream_id": stream_id,
                    "stage_id": stage_id,
                    "total_stages": total_stages,
                    "commit": commit,
                    "abort": abort,
                    "pages": pages,
                    "sources": sources,
                }
            }))
            .await?;
        let delivered = response
            .get("delivered")
            .and_then(Value::as_u64)
            .ok_or_else(|| DataFlowError::Invalid("staged preload wave delivery receipt".into()))?;
        Ok(delivered as usize)
    }

    /// Compact staged-wave dispatch sending `components` and `page_ids` without
    /// expanding the `components x page_ids` Cartesian product in JSON.
    #[allow(clippy::too_many_arguments)]
    pub async fn notify_staged_preload_wave_compact_async(
        &self,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        commit: bool,
        abort: bool,
        parameter: &str,
        revision: &str,
        schema: &str,
        components: &[String],
        page_ids: &[u64],
    ) -> Result<usize> {
        self.notify_staged_preload_wave_compact_for_owner_async(
            None,
            request,
            stream_id,
            stage_id,
            total_stages,
            commit,
            abort,
            parameter,
            revision,
            schema,
            components,
            page_ids,
            None,
            None,
            &[],
        )
        .await
    }

    /// Compact staged-wave dispatch allowing an explicit `owner` override (e.g.
    /// a worker process dispatching a stage wave on behalf of the frontend's
    /// request `OwnerToken` obtained from the delegated `KvAuthority`).
    #[allow(clippy::too_many_arguments)]
    pub async fn notify_staged_preload_wave_compact_for_owner_async(
        &self,
        owner_override: Option<crate::lifecycle::OwnerToken>,
        request: u64,
        stream_id: u64,
        stage_id: u32,
        total_stages: u32,
        commit: bool,
        abort: bool,
        parameter: &str,
        revision: &str,
        schema: &str,
        components: &[String],
        page_ids: &[u64],
        device_ordinal: Option<u32>,
        page_offset: Option<usize>,
        page_valid_tokens: &[(u64, u32, u32)],
    ) -> Result<usize> {
        let owner = match owner_override {
            Some(token) => token,
            None => self.owner()?,
        };
        let mut req = json!({
            "operation": "notify_staged_preload_wave",
            "owner": owner,
            "request": request,
            "stream_id": stream_id,
            "stage_id": stage_id,
            "total_stages": total_stages,
            "commit": commit,
            "abort": abort,
            "parameter": parameter,
            "revision": revision,
            "schema": schema,
            "components": components,
            "page_ids": page_ids,
            "device_ordinal": device_ordinal,
        });
        if let Some(offset) = page_offset {
            req["page_offset"] = json!(offset);
        }
        if !page_valid_tokens.is_empty() {
            req["page_valid_tokens"] = json!(page_valid_tokens);
        }
        let response = self
            .call_async(json!({
                "method": "transfer",
                "request": req
            }))
            .await?;
        let delivered = response
            .get("delivered")
            .and_then(Value::as_u64)
            .ok_or_else(|| DataFlowError::Invalid("staged preload wave delivery receipt".into()))?;
        Ok(delivered as usize)
    }

    /// Graph ownership is independent of a history binding or KV topology.
    pub fn hold_session(&self,request:u64,session:&str,role:&str,ipc:&str)->Result<Value> {
        omni_native_runtime::task::block_on(self.hold_session_async(request,session,role,ipc))
    }
    pub async fn hold_session_async(&self,request:u64,session:&str,role:&str,ipc:&str)->Result<Value> {
        let owner=self.owner()?;
        self.call_async(json!({"method":"hold_session","owner":owner,"request":request,
            "session":session,"role":role,"ipc":ipc})).await
    }
    pub fn activate_session_service(&self,request:u64,session:&str,service_id:&str)->Result<Value> {
        omni_native_runtime::task::block_on(self.activate_session_async(request,session,service_id))
    }
    pub async fn activate_session_async(&self,request:u64,session:&str,service_id:&str)->Result<Value> {
        let wire=json!({"method":"activate_session","owner":self.owner()?,"request":request,"session":session,"service_id":service_id});
        self.call_async(wire).await
    }
    /// Continue one request's successful activation without reclaiming routing.
    pub async fn ensure_session_service_async(&self,request:u64,session:&str,service_id:&str)->Result<()> {
        let receipt=self.call_async(json!({"method":"activate_session","owner":self.owner()?,"request":request,
            "session":session,"service_id":service_id,"ensure":true,"receipt_only":true})).await?;
        if receipt.get("activated").and_then(Value::as_bool)!=Some(true) {
            return Err(DataFlowError::Invalid("session activation receipt unconfirmed".into()));
        }
        Ok(())
    }
    /// Drop optional cache pins after an execution's physical retirement.
    /// Live request resources remain owned by their existing native leases.
    pub async fn release_session_cache_protection_async(&self,request:u64,session:&str)->Result<()> {
        let receipt=self.call_async(json!({"method":"release_session_cache_protection",
            "owner":self.owner()?,"request":request,"session":session})).await?;
        if receipt.get("released").and_then(Value::as_u64).is_none() {
            return Err(DataFlowError::Invalid("cache protection release receipt unconfirmed".into()));
        }
        Ok(())
    }
    pub fn session_service(&self,session:&str)->Result<Value> {self.call(json!({"method":"session_service","session":session}))}
    pub fn retire_session_service(&self,request:u64,session:&str,service_id:&str)->Result<Value> {
        self.call(json!({"method":"retire_session_service","owner":self.owner()?,"request":request,"session":session,"service_id":service_id}))
    }
    pub fn begin_named_request(&self,name:&str,session:Option<&str>)->Result<u64> {
        omni_native_runtime::task::block_on(self.begin_named_request_owned(name,session,None))
    }
    /// Register before inspecting admission state: a begin/cancel notification
    /// cannot be lost between checking the index and suspending this caller.
    pub async fn begin_named_request_async(self:&std::sync::Arc<Self>,name:&str,session:Option<&str>)->Result<u64> {
        self.begin_named_request_with_allocation_wait_async(name,session,None).await
    }
    /// Optional bounded initial/growth allocation waits in milliseconds.
    /// Zero attempts admission once, without parking on capacity pressure.
    pub async fn begin_named_request_with_allocation_wait_async(self:&std::sync::Arc<Self>,name:&str,session:Option<&str>,allocation_wait_ms:Option<[u64;2]>)->Result<u64> {
        // The caller observes admission; the original native task must finish
        // clearing pending even if that observer disappears during MM IO.
        let client=self.clone();let name=name.to_owned();let session=session.map(str::to_owned);
        let (sender,result)=omni_native_runtime::promise::promise();
        omni_native_runtime::task::Task::spawn_background(async move {
            sender.resolve(client.begin_named_request_owned(&name,session.as_deref(),allocation_wait_ms).await);
        });
        result.await.ok_or_else(||DataFlowError::Stale("request admission observer closed".into()))?
    }
    async fn begin_named_request_owned(&self,name:&str,session:Option<&str>,allocation_wait_ms:Option<[u64;2]>)->Result<u64> {
        let owner=self.owner()?;let key=key(name,session)?;
        let id=loop {
            let mut changed=Box::pin(self.requests_changed.notified());
            changed.as_mut().enable();
            {
                let mut requests=self.requests.lock();
                self.owner()?;
                if let Some(entry)=requests.get(&key) {
                    if entry.closing {return Err(DataFlowError::Stale("request cleanup is not acknowledged".into()));}
                    if entry.ready {return Ok(entry.id);}
                } else {
                    // A finished child can disappear from the live index while
                    // its parent still retains the original family projection.
                    // Rebinding that alias would let old parent cleanup act on
                    // a different native request. Reuse the family index until
                    // its original parent has physically retired.
                    if requests.values().any(|entry|entry.children.contains(&key)) {
                        return Err(DataFlowError::Stale("child alias belongs to an unretired request family".into()));
                    }
                    if requests.len()>=65536 {return Err(DataFlowError::Exhausted("native named requests".into()));}
                    let id=self.next_request_id()?;
                    requests.insert(key.clone(),NamedRequest {publication_owner:None,id,ready:false,closing:false,pending:true,cancelled:false,release_started:false,release_submitted:false,children:Vec::new(),children_sealed:false,ephemeral_child_high:None,ephemeral_parent:None,child_batches:Default::default(),preloads:Default::default(),peer_subscribers:Default::default(),early_kv_prefetch:None});
                    break id;
                }
            }
            changed.await;
        };
        let result=self.call_async(json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,"request":id,"name":name,"session":session,"allocation_wait_ms":allocation_wait_ms,
            "trace":session.map(|session|json!({"session_id":session,"gc_id":name}))}})).await;
        let mut requests=self.requests.lock();
        if let Some(entry)=requests.get_mut(&key).filter(|entry|entry.id==id) {
            entry.pending=false;
            if result.is_ok() && !entry.closing {entry.ready=true;} else {entry.closing=true;}
        } else {
            drop(requests);self.requests_changed.notify_waiters();
            return Err(DataFlowError::Stale("request cancelled during admission".into()));
        }
        drop(requests);self.requests_changed.notify_waiters();
        result.map(|_|id)
    }
    /// Names are only projections of an atomically admitted native request family.
    /// The original parent scope owns cancellation and retirement of every child.
    /// The admission task outlives its observer so cancellation cannot strand
    /// the pending gate while the daemon may still accept the original family.
    pub async fn begin_named_children_async(self:&std::sync::Arc<Self>,name:&str,session:Option<&str>,count:usize)->Result<Value> {
        let client=self.clone();let name=name.to_owned();let session=session.map(str::to_owned);
        let (sender,result)=omni_native_runtime::promise::promise();
        omni_native_runtime::task::Task::spawn_background(async move {
            sender.resolve(client.begin_named_children_owned(&name,session.as_deref(),count).await);
        });
        result.await.ok_or_else(||DataFlowError::Stale("child admission observer closed".into()))?
    }
    async fn begin_named_children_owned(&self,name:&str,session:Option<&str>,count:usize)->Result<Value> {
        if count==0 || count>256 {return Err(DataFlowError::Invalid("child request count must be 1..256".into()));}
        let owner=self.owner()?;let parent_key=key(name,session)?;
        let (parent,children)={
            let mut requests=self.requests.lock();self.owner()?;
            let entry=requests.get(&parent_key).ok_or_else(||DataFlowError::NotFound("parent request is not admitted".into()))?;
            if !entry.ready || entry.closing || entry.pending || entry.children_sealed {return Err(DataFlowError::Stale("parent request is not ready for child admission".into()));}
            if entry.ephemeral_child_high.is_some() || !entry.children.is_empty() {return Err(DataFlowError::Invalid("parent request already has an explicit child family".into()));}
            if requests.len()+count>65536 {return Err(DataFlowError::Exhausted("native named requests".into()));}
            let parent=entry.id;
            let mut children=Vec::with_capacity(count);
            for _ in 0..count {
                let id=self.next_request_id()?;
                let child_name=format!("native-child:{}:{}",owner.id,id);
                let child_session=format!("native-child:{}:{}:{}",owner.epoch,owner.id,id);
                children.push((id,child_name,child_session));
            }
            let child_keys=children.iter().map(|(_,name,session)|(name.clone(),Some(session.clone()))).collect::<Vec<_>>();
            // External names are caller-controlled even when they happen to
            // equal our generated projection. Check the entire new family
            // before mutating its parent or replacing any admitted entry.
            if child_keys.iter().any(|child|requests.contains_key(child)
                || requests.values().any(|entry|entry.children.contains(child))) {
                return Err(DataFlowError::Invalid("child alias is already owned by a request family".into()));
            }
            let parent_entry=requests.get_mut(&parent_key).unwrap();
            parent_entry.pending=true;parent_entry.children=child_keys;
            for (id,name,session) in &children {
                requests.insert((name.clone(),Some(session.clone())),NamedRequest {publication_owner:None,id:*id,ready:false,closing:false,pending:true,cancelled:false,release_started:false,release_submitted:false,children:Vec::new(),children_sealed:false,ephemeral_child_high:None,ephemeral_parent:None,child_batches:Default::default(),preloads:Default::default(),peer_subscribers:Default::default(),early_kv_prefetch:None});
            }
            (parent,children)
        };
        let wire_children=children.iter().map(|(id,_,session)|(*id,session)).collect::<Vec<_>>();
        let result=self.call_async(json!({"method":"transfer","request":{
            "operation":"begin_request_children","owner":owner,"parent":parent,"children":wire_children}})).await;
        let mut requests=self.requests.lock();
        let parent_closing=requests.get(&parent_key).is_none_or(|entry|entry.closing || entry.children_sealed);
        if let Some(entry)=requests.get_mut(&parent_key) {entry.pending=false;if result.is_err() {entry.closing=true;}}
        for (_,name,session) in &children {
            if let Some(entry)=requests.get_mut(&(name.clone(),Some(session.clone()))) {
                entry.pending=false;entry.ready=result.is_ok() && !parent_closing;
                entry.closing|=parent_closing || result.is_err();
            }
        }
        drop(requests);self.requests_changed.notify_waiters();
        result?;
        if parent_closing {return Err(DataFlowError::Cancelled);}
        Ok(json!(children.into_iter().enumerate().map(|(index,(id,name,session))|
            json!({"index":index,"request":id,"name":name,"session":session})).collect::<Vec<_>>()))
    }
    /// Register the complete projection before IO, and keep the native
    /// continuation alive if its observer is dropped. Cleanup uses the existing
    /// pending/closing gate and original family index, never a separate owner.
    /// Sessions are explicit data identities, not generated child aliases.
    /// Several children may use the same session while retaining distinct IDs.
    pub async fn begin_named_child_batch_async(self:&std::sync::Arc<Self>,name:&str,session:Option<&str>,batch:u64,child_sessions:Vec<String>)->Result<Value> {
        let client=self.clone();let name=name.to_owned();let session=session.map(str::to_owned);
        let (sender,result)=omni_native_runtime::promise::promise();
        omni_native_runtime::task::Task::spawn_background(async move {
            sender.resolve(client.begin_named_child_batch_owned(&name,session.as_deref(),batch,child_sessions).await);
        });
        result.await.ok_or_else(||DataFlowError::Stale("child batch admission observer closed".into()))?
    }
    pub async fn begin_named_ephemeral_child_batch_async(self:&std::sync::Arc<Self>,name:&str,session:Option<&str>,batch:u64,child_sessions:Vec<String>)->Result<Value> {
        let client=self.clone();let name=name.to_owned();let session=session.map(str::to_owned);
        let (sender,result)=omni_native_runtime::promise::promise();
        omni_native_runtime::task::Task::spawn_background(async move {
            sender.resolve(client.begin_named_child_batch_with_lifecycle_owned(&name,session.as_deref(),batch,child_sessions,ChildBatchLifecycle::Ephemeral).await);
        });
        result.await.ok_or_else(||DataFlowError::Stale("child batch admission observer closed".into()))?
    }
    async fn begin_named_child_batch_owned(self:&std::sync::Arc<Self>,name:&str,session:Option<&str>,batch:u64,child_sessions:Vec<String>)->Result<Value> {
        self.begin_named_child_batch_with_lifecycle_owned(name,session,batch,child_sessions,ChildBatchLifecycle::Persistent).await
    }
    async fn begin_named_child_batch_with_lifecycle_owned(self:&std::sync::Arc<Self>,name:&str,session:Option<&str>,batch:u64,child_sessions:Vec<String>,lifecycle:ChildBatchLifecycle)->Result<Value> {
        let count=child_sessions.len();
        if child_sessions.iter().any(|session|session.is_empty() || session.len()>1024 || session.contains('\0')) {
            return Err(DataFlowError::Invalid("child batch sessions".into()));
        }
        if batch==0 || count==0 || count>256 {return Err(DataFlowError::Invalid("child batch identity/count".into()));}
        let owner=self.owner()?;let parent_key=key(name,session)?;
        let (parent,children,admission)={
            let mut requests=self.requests.lock();self.owner()?;
            let entry=requests.get(&parent_key).ok_or_else(||DataFlowError::NotFound("parent request is not admitted".into()))?;
            if !entry.ready || entry.closing || entry.pending || entry.children_sealed {return Err(DataFlowError::Stale("parent request is not ready for child admission".into()));}
            if !entry.children.is_empty() && entry.child_batches.is_empty() {
                return Err(DataFlowError::Invalid("parent has a legacy child family".into()));
            }
            let parent=entry.id;let previous=entry.child_batches.get(&batch).cloned();
            match lifecycle {
                ChildBatchLifecycle::Persistent if entry.ephemeral_child_high.is_some()=>return Err(DataFlowError::Invalid("ephemeral family requires explicit lifecycle".into())),
                ChildBatchLifecycle::Ephemeral=> {
                    if entry.ephemeral_child_high.is_none() && (!entry.children.is_empty() || !entry.child_batches.is_empty()) {
                        return Err(DataFlowError::Invalid("cannot change a live persistent family lifecycle".into()));
                    }
                    if previous.is_none() && entry.ephemeral_child_high.is_some_and(|high|batch<=high) {
                        return Err(DataFlowError::Stale("ephemeral batch retired or out of order".into()));
                    }
                },_=>{},
            }
            let children=if let Some(children)=previous.as_ref() {
                if children.len()!=count || children.iter().zip(&child_sessions).any(|((_,_,session),expected)|session!=expected) {return Err(DataFlowError::Invalid("child batch replay changed sessions or count".into()));}
                children.clone()
            } else {
                if requests.len()+count>65536 || entry.children.len()+count>65536 {
                    return Err(DataFlowError::Exhausted("native child batch projections".into()));
                }
                let mut children=Vec::with_capacity(count);
                for child_session in &child_sessions {
                    let id=self.next_request_id()?;
                    children.push((id,format!("native-child:{}:{}",owner.id,id),child_session.clone()));
                }
                children
            };
            let child_keys=children.iter().map(|(_,name,session)|(name.clone(),Some(session.clone()))).collect::<Vec<_>>();
            if previous.is_none() && child_keys.iter().any(|child|requests.contains_key(child)
                || requests.values().any(|entry|entry.children.contains(child))) {
                return Err(DataFlowError::Invalid("child alias is already owned by a request family".into()));
            }
            let admission=super::NativeChildBatch::prepare_with_lifecycle(self.clone(),parent,batch,
                children.iter().map(|(id,_,session)|(*id,session.clone())).collect(),lifecycle)?;
            let entry=requests.get_mut(&parent_key).unwrap();entry.pending=true;
            if previous.is_none() {
                if lifecycle==ChildBatchLifecycle::Ephemeral {entry.ephemeral_child_high=Some(batch);}
                entry.children.extend(child_keys);entry.child_batches.insert(batch,children.clone());
                for (id,name,session) in &children {
                    requests.insert((name.clone(),Some(session.clone())),NamedRequest {publication_owner:None,id:*id,ready:false,closing:false,pending:true,cancelled:false,release_started:false,release_submitted:false,children:Vec::new(),children_sealed:false,ephemeral_child_high:None,ephemeral_parent:(lifecycle==ChildBatchLifecycle::Ephemeral).then(||(parent_key.clone(),batch)),child_batches:Default::default(),preloads:Default::default(),peer_subscribers:Default::default(),early_kv_prefetch:None});
                }
            }
            (parent,children,admission)
        };
        let result=admission.admit_async().await;
        let mut requests=self.requests.lock();
        let parent_closing=requests.get(&parent_key).is_none_or(|entry|entry.id!=parent || entry.closing || entry.children_sealed);
        if let Some(entry)=requests.get_mut(&parent_key).filter(|entry|entry.id==parent) {
            entry.pending=false;if result.is_err() {entry.closing=true;}
        }
        for (id,name,session) in &children {
            if let Some(entry)=requests.get_mut(&(name.clone(),Some(session.clone()))).filter(|entry|entry.id==*id) {
                entry.pending=false;entry.ready=result.is_ok() && !parent_closing;
                entry.closing|=parent_closing || result.is_err();
            }
        }
        drop(requests);self.requests_changed.notify_waiters();result?;
        if parent_closing {return Err(DataFlowError::Cancelled);}
        Ok(json!(children.into_iter().enumerate().map(|(index,(id,name,session))|
            json!({"index":index,"request":id,"name":name,"session":session})).collect::<Vec<_>>()))
    }
    /// Pure projection of the original family index; no additional lifetime state.
    pub fn named_request_is_child(&self,name:&str,session:Option<&str>)->Result<bool> {
        self.owner()?;let child=key(name,session)?;
        Ok(self.requests.lock().values().any(|request|request.children.contains(&child)))
    }
    pub fn named_request_children(&self,name:&str,session:Option<&str>)->Result<Value> {
        self.owner()?;let parent_key=key(name,session)?;let requests=self.requests.lock();
        let Some(parent)=requests.get(&parent_key) else {return Ok(json!([]));};
        Ok(json!(parent.children.iter().enumerate().filter_map(|(index,child)|
            requests.get(child).map(|entry|json!({"index":index,"request":entry.id,"name":child.0,"session":child.1}))).collect::<Vec<_>>()))
    }
    /// Seal child admission, then attempt every child cleanup even on failure.
    /// The parent is not released: it still owns its ordinary resources. Use
    /// finish_named_child_batch_async when later batches must remain admissible.
    pub async fn finish_named_children_async(&self,name:&str,session:Option<&str>,cancel:bool)->Result<()> {
        let parent_key=key(name,session)?;self.owner()?;
        let children={
            let mut requests=self.requests.lock();
            // Seal child admission before snapshotting the original family.
            // Parent resources remain usable; only later fanout is forbidden.
            let keys=if let Some(entry)=requests.get_mut(&parent_key) {
                entry.children_sealed=true;entry.children.clone()
            } else {Vec::new()};
            keys.iter().filter_map(|child|requests.get(child).map(|entry|(child.clone(),entry.id))).collect::<Vec<_>>()
        };
        self.finish_child_generations_async(children,cancel).await
    }
    /// Retire only this original batch, leaving later batches admissible.
    /// Whole-family cleanup above permanently seals the parent's fanout.
    pub async fn finish_named_child_batch_async(&self,name:&str,session:Option<&str>,batch:u64,cancel:bool)->Result<()> {
        let parent_key=key(name,session)?;self.owner()?;
        let children={
            let requests=self.requests.lock();
            let Some(parent)=requests.get(&parent_key) else {return Ok(())};
            let members=parent.child_batches.get(&batch)
                .ok_or_else(||DataFlowError::NotFound("child batch is not registered".into()))?;
            members.iter().map(|(id,name,session)|((name.clone(),Some(session.clone())),*id)).collect()
        };
        self.finish_child_generations_async(children,cancel).await
    }
    async fn finish_child_generations_async(&self,children:Vec<(RequestKey,u64)>,cancel:bool)->Result<()> {
        // Capture every original generation before the first await. Another
        // observer can retire the parent while this group waits on one child,
        // after which even a generated child alias is available for reuse.
        let mut first=None;
        if cancel {
            for ((name,session),id) in &children {
                if let Err(error)=self.cancel_named_generation_async(name,session.as_deref(),Some(*id)).await {if first.is_none() {first=Some(error);}}
            }
        }
        for ((name,session),id) in &children {
            if let Err(error)=self.finish_named_generation_async(name,session.as_deref(),cancel,Some(*id)).await {if first.is_none() {first=Some(error);}}
        }
        match first {Some(error)=>Err(error),None=>Ok(())}
    }
    pub fn resolve_named_request(&self,name:&str,session:Option<&str>)->Result<u64> {
        self.owner()?;let key=key(name,session)?;
        let requests=self.requests.lock();
        match requests.get(&key) {
            // Keep the original explicit cancellation reason while this owner
            // is physically draining. A late input has performed no IO yet;
            // its typed cancellation is distinct from missing admission.
            Some(entry) if entry.cancelled=>Err(DataFlowError::Cancelled),
            Some(entry) if entry.ready && !entry.closing=>Ok(entry.id),
            _=>Err(DataFlowError::NotFound("request is not admitted or already closed".into())),
        }
    }
    /// Cleanup lookup cannot admit work or resurrect a missing external name.
    pub fn cleanup_named_request_id(&self,name:&str,session:Option<&str>)->Result<Option<u64>> {
        self.owner()?;let key=key(name,session)?;Ok(self.requests.lock().get(&key).map(|entry|entry.id))
    }
    async fn closing_named_request_id_async(&self,name:&str,session:Option<&str>,cancel:bool)->Result<Option<u64>> {
        self.closing_named_generation_async(name,session,cancel,None).await
    }
    async fn closing_named_generation_async(&self,name:&str,session:Option<&str>,cancel:bool,mut generation:Option<u64>)->Result<Option<u64>> {
        self.owner()?;let key=key(name,session)?;
        loop {
            let mut changed=Box::pin(self.requests_changed.notified());
            changed.as_mut().enable();
            let newly_closing={
                let mut requests=self.requests.lock();self.owner()?;
                let Some(original)=requests.get(&key) else {return Ok(None)};
                if generation.is_some_and(|id|id!=original.id) {return Ok(None);}
                // A notification is not a reservation of this external name.
                // Keep the first native identity across admission waits, before
                // fencing either the parent or its projected child family.
                generation=Some(original.id);
                let children=original.children.clone();
                for child in children {if let Some(entry)=requests.get_mut(&child) {entry.closing=true;}}
                let Some(entry)=requests.get_mut(&key) else {return Ok(None)};
                let newly_closing=!entry.closing;
                entry.closing=true;entry.cancelled|=cancel;
                if !entry.pending {return Ok(Some(entry.id));}
                newly_closing
            };
            // Fence local admission immediately, order MM cancel after begin.
            // Other begin waiters must observe the fence before this await.
            if newly_closing { self.requests_changed.notify_waiters(); }
            changed.await;
        }
    }
    pub fn cancel_named_request(&self,name:&str,session:Option<&str>)->Result<Value> {
        omni_native_runtime::task::block_on(self.cancel_named_request_async(name,session))
    }
    pub async fn cancel_named_request_async(&self,name:&str,session:Option<&str>)->Result<Value> {
        self.cancel_named_generation_async(name,session,None).await
    }
    /// Cancel only the already captured native request. A late owner may not
    /// fence a successor which reuses the same external name. This signals
    /// cancellation; callers must still join the original physical IO.
    pub async fn cancel_named_request_generation_async(&self,name:&str,session:Option<&str>,generation:u64)->Result<Value> {
        self.cancel_named_generation_async(name,session,Some(generation)).await
    }
    /// Fence new named work, but let captured native owners publish completed
    /// data and join original receipts before final MM request cancellation.
    pub async fn interrupt_named_request_capacity_waits_async(&self,name:&str,session:Option<&str>,generation:Option<u64>)->Result<Value> {
        let owner=self.owner()?;
        let Some(id)=self.closing_named_generation_async(name,session,true,generation).await? else {return Ok(json!({"already_closed":true}));};
        self.call_async(json!({"method":"transfer","request":{"operation":"interrupt_request_capacity_waits","owner":owner,"request":id}})).await
    }
    async fn cancel_named_generation_async(&self,name:&str,session:Option<&str>,generation:Option<u64>)->Result<Value> {
        let owner=self.owner()?;
        let Some(id)=self.closing_named_generation_async(name,session,true,generation).await? else {return Ok(json!({"already_closed":true}));};
        self.call_async(json!({"method":"transfer","request":{"operation":"cancel_request","owner":owner,"request":id}})).await
    }
    pub fn finish_named_request(&self,name:&str,session:Option<&str>,cancel:bool)->Result<Value> {
        omni_native_runtime::task::block_on(self.finish_named_request_async(name,session,cancel))
    }
    /// Submit release once. Subsequent exchanges only observe physical retirement;
    /// neither an observer timeout nor a disconnected socket replays mutation.
    pub async fn finish_named_request_async(&self,name:&str,session:Option<&str>,cancel:bool)->Result<Value> {
        self.finish_named_generation_with_integrity_async(name,session,cancel,None,false).await
    }
    pub async fn finish_named_request_with_integrity_async(&self,name:&str,session:Option<&str>,cancel:bool,verify_global_integrity:bool)->Result<Value> {
        self.finish_named_generation_with_integrity_async(name,session,cancel,None,verify_global_integrity).await
    }
    /// Join only the captured request generation, including all accepted IO.
    /// Delayed cleanup cannot close a successor reusing the external name.
    pub async fn finish_named_request_generation_async(&self,name:&str,session:Option<&str>,generation:u64,cancel:bool)->Result<Value> {
        self.finish_named_generation_with_integrity_async(name,session,cancel,Some(generation),false).await
    }
    async fn finish_named_generation_async(&self,name:&str,session:Option<&str>,cancel:bool,generation:Option<u64>)->Result<Value> {
        self.finish_named_generation_with_integrity_async(name,session,cancel,generation,false).await
    }
    async fn finish_named_generation_with_integrity_async(&self,name:&str,session:Option<&str>,cancel:bool,generation:Option<u64>,verify_global_integrity:bool)->Result<Value> {
        let owner=self.owner()?;
        let Some(id)=self.closing_named_generation_async(name,session,cancel,generation).await? else {
            return Ok(json!({"already_closed":true}));
        };
        let key=key(name,session)?;
        let (submitted,outcome)=self.release_named_generation_outcome_async(&key,owner,id,verify_global_integrity && !cancel).await;
        if outcome.result.as_ref().is_ok_and(|receipt|receipt.get("released").and_then(Value::as_bool)==Some(true)) {
            return outcome.result;
        }
        // A decoded server error from `release_request` (e.g. Busy/Quarantined
        // during global integrity verification) rejected the call before MM
        // entered `releasing = true`. Calling `observe_request_release` would
        // return `request release has not been submitted`, masking the real
        // error and stranding `release_started = true`.
        if submitted && outcome.result.is_err() && outcome.progress!=super::rpc::RpcCallProgress::Submitted {
            return outcome.result;
        }
        // Losing a mutation ACK does not remove the original physical drain
        // obligation. Observation never replays release or resolves a new name.
        let receipt=self.wait_request_release_async(owner,id).await?;
        let mut requests=self.requests.lock();
        remove_family(&mut requests,&key,id);
        drop(requests);self.requests_changed.notify_waiters();
        outcome.result?;
        Ok(receipt)
    }
    /// Observe the original retirement ledger after a release submission.
    /// Expiry renews observation only; an ambiguous mutation is never retried.
    pub async fn wait_request_release_async(&self,owner:crate::lifecycle::OwnerToken,id:u64)->Result<Value> {
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(30);
        let receipt=loop {
            let receipt=self.observe_request_release_async(owner,id).await?;
            match receipt.get("released").and_then(Value::as_bool) {
                Some(true)=>break receipt,
                Some(false)=>{},
                None=>return Err(DataFlowError::Invalid("native request release observation".into())),
            }
            if std::time::Instant::now()>=deadline {
                return Err(DataFlowError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut,
                    format!("native request release not acknowledged; ownership retained; owner={} request={} observation={receipt}",owner.id,id))));
            }
        };
        Ok(receipt)
    }
    pub async fn release_request_and_wait_async(&self,request:u64)->Result<Value> {
        self.release_request_and_wait_owned_async(self.owner()?,request).await
    }
    /// Retire the original delegated scope through the same physical ACK path.
    pub(crate) async fn release_request_and_wait_owned_async(&self,owner:crate::lifecycle::OwnerToken,request:u64)->Result<Value> {
        self.release_request_with_integrity_async(owner,request,false).await
    }
    pub async fn release_request_with_integrity_async(&self,owner:crate::lifecycle::OwnerToken,request:u64,verify_global_integrity:bool)->Result<Value> {
        self.owner()?;
        let mut req=json!({"operation":"release_request","owner":owner,"request":request});
        if verify_global_integrity {
            req["verify_global_integrity"]=json!(true);
        }
        let outcome=self.call_observed_async(json!({"method":"transfer","request":req})).await;
        if outcome.result.as_ref().is_ok_and(|receipt|receipt.get("released").and_then(Value::as_bool)==Some(true)) {return outcome.result;}
        if outcome.result.is_err() && outcome.progress!=super::rpc::RpcCallProgress::Submitted {
            return outcome.result;
        }
        // Serving, weight and mapping cleanup use native IDs without a named
        // projection. A lost mutation ACK still requires the same original
        // physical retirement observation; it cannot be an early return.
        let receipt=self.wait_request_release_async(owner,request).await?;
        outcome.result?;
        Ok(receipt)
    }
    pub fn end_named_request(&self,name:&str,session:Option<&str>,cancel:bool)->Result<Value> {
        omni_native_runtime::task::block_on(self.end_named_request_async(name,session,cancel))
    }
    pub async fn end_named_request_async(&self,name:&str,session:Option<&str>,cancel:bool)->Result<Value> {
        self.end_named_request_with_integrity_async(name,session,cancel,false).await
    }
    pub async fn end_named_request_with_integrity_async(&self,name:&str,session:Option<&str>,cancel:bool,verify_global_integrity:bool)->Result<Value> {
        let owner=self.owner()?;let key=key(name,session)?;
        let Some(id)=self.closing_named_request_id_async(name,session,cancel).await? else{return Ok(json!({"already_closed":true}));};
        self.release_named_generation_with_integrity_async(&key,owner,id,verify_global_integrity && !cancel).await
    }
    async fn release_named_generation_async(&self,key:&RequestKey,owner:crate::lifecycle::OwnerToken,id:u64)->Result<Value> {
        self.release_named_generation_with_integrity_async(key,owner,id,false).await
    }
    async fn release_named_generation_with_integrity_async(&self,key:&RequestKey,owner:crate::lifecycle::OwnerToken,id:u64,verify_global_integrity:bool)->Result<Value> {
        let (_,outcome)=self.release_named_generation_outcome_async(key,owner,id,verify_global_integrity).await;
        outcome.result
    }
    async fn release_named_generation_outcome_async(&self,key:&RequestKey,owner:crate::lifecycle::OwnerToken,id:u64,verify_global_integrity:bool)->(bool,super::rpc::RpcCallOutcome) {
        enum ReleaseAction { Submit, Observe, AlreadyClosed }
        struct ReleaseInflightGuard<'a> {
            client: &'a RpcClient,
            key: &'a RequestKey,
            id: u64,
            active: bool,
        }
        impl Drop for ReleaseInflightGuard<'_> {
            fn drop(&mut self) {
                if !self.active { return; }
                // Dropped callers persist uncertainty so concurrent observers
                // wake and inspect MM instead of hanging or replaying release.
                let mut requests=self.client.requests.lock();
                if let Some(entry)=requests.get_mut(self.key).filter(|entry|entry.id==self.id && entry.release_started) {
                    entry.release_submitted=true;
                }
                drop(requests);
                self.client.requests_changed.notify_waiters();
            }
        }
        let mut waited=false;
        let action=loop {
            let mut changed=Box::pin(self.requests_changed.notified());
            changed.as_mut().enable();
            let next={
                let mut requests=self.requests.lock();
                match requests.get_mut(key).filter(|entry|entry.id==id) {
                    None=>Some(if waited {ReleaseAction::AlreadyClosed} else {ReleaseAction::Observe}),
                    Some(entry) if !entry.release_started=>{
                        // Persist uncertainty before awaiting RPC; dropped callers
                        // cannot cause a second release of the original generation.
                        entry.release_started=true;
                        entry.release_submitted=false;
                        Some(ReleaseAction::Submit)
                    },
                    Some(entry) if entry.release_submitted=>Some(ReleaseAction::Observe),
                    Some(_)=>None,
                }
            };
            if let Some(action)=next {break action;}
            waited=true;
            changed.await;
        };
        match action {
            ReleaseAction::AlreadyClosed=>(
                false,
                super::rpc::RpcCallOutcome {
                    progress:super::rpc::RpcCallProgress::ReplyDecoded,
                    result:Ok(json!({"released":true,"already_closed":true})),
                },
            ),
            ReleaseAction::Submit=>{
                let mut guard=ReleaseInflightGuard {client:self,key,id,active:true};
                let mut req=json!({"operation":"release_request","owner":owner,"request":id});
                if verify_global_integrity {
                    req["verify_global_integrity"]=json!(true);
                }
                let outcome=self.call_observed_async(json!({"method":"transfer","request":req})).await;
                guard.active=false;
                let mut requests=self.requests.lock();
                if outcome.result.as_ref().is_ok_and(|reply|reply.get("released").and_then(Value::as_bool)==Some(true)) {
                    remove_family(&mut requests,key,id);
                } else if outcome.result.is_err() && outcome.progress!=super::rpc::RpcCallProgress::Submitted {
                    if let Some(entry)=requests.get_mut(key).filter(|entry|entry.id==id) {
                        entry.release_started=false;
                        entry.release_submitted=false;
                    }
                } else if let Some(entry)=requests.get_mut(key).filter(|entry|entry.id==id) {
                    entry.release_submitted=true;
                }
                drop(requests);
                self.requests_changed.notify_waiters();
                (true,outcome)
            },
            ReleaseAction::Observe=>{
                // end_request callers may poll too. Refresh the original ledger,
                // without replaying mutation or touching a same-name successor.
                let outcome=super::rpc::RpcCallOutcome {
                    progress:super::rpc::RpcCallProgress::ReplyDecoded,
                    result:self.observe_request_release_async(owner,id).await,
                };
                if outcome.result.as_ref().is_ok_and(|reply|reply.get("released").and_then(Value::as_bool)==Some(true)) {
                    let mut requests=self.requests.lock();
                    remove_family(&mut requests,key,id);
                    drop(requests);self.requests_changed.notify_waiters();
                }
                (false,outcome)
            }
        }
    }
    pub async fn record_compute_observation_async(
        &self,
        parameter: Option<String>,
        resource: Option<String>,
        prefix_tokens: usize,
        extend_tokens: usize,
        compute_us: u64,
        active_inflight: usize,
    ) -> Result<Value> {
        let gate_key = parameter
            .as_deref()
            .filter(|val| !val.is_empty())
            .or_else(|| resource.as_deref().filter(|val| !val.is_empty()))
            .unwrap_or("")
            .to_owned();
        if !gate_key.is_empty() {
            let now = std::time::Instant::now();
            if self
                .compute_obs_disabled_until
                .lock()
                .get(&gate_key)
                .is_some_and(|&until| now < until)
            {
                return Ok(json!({"recorded": false, "prefix_cost_enabled": false, "cached": true}));
            }
        }
        let reply = self.call_async(json!({
            "method": "record_compute_observation",
            "parameter": parameter,
            "resource": resource,
            "prefix_tokens": prefix_tokens,
            "extend_tokens": extend_tokens,
            "compute_us": compute_us,
            "active_inflight": active_inflight,
        }))
        .await?;
        if !gate_key.is_empty() {
            if reply["prefix_cost_enabled"] == false {
                self.compute_obs_disabled_until
                    .lock()
                    .insert(gate_key, std::time::Instant::now() + std::time::Duration::from_secs(30));
            } else {
                self.compute_obs_disabled_until.lock().remove(&gate_key);
            }
        }
        Ok(reply)
    }
    pub async fn tier_cost_snapshot_async(&self, parameter: Option<String>) -> Result<Value> {
        self.call_async(json!({
            "method": "tier_cost_snapshot",
            "parameter": parameter,
        }))
        .await
    }
}

#[cfg(test)]
#[path="requests_tests.rs"]
mod tests;
