//! Engine integration has no embedding-language scheduling or routing callbacks.
use super::{
    network::{NativeTransport, NativeNetworkBindings},
    registry::{HandlerRegistry, HandlerSet},
    MessageFamily,
};
use crate::{
    execution::{engine::WeakControlFlowEngine, ControlFlowEngine, ExecutionTransport},
    graph::compiler::CompiledGraph,
    protocol::{Event, RequestKey, ResultEnvelope, TerminalStatus, WorkBatch},
    runtime::models::Fields,
    Error, Result,
};
use serde_json::Value;
use std::sync::{atomic::{AtomicU64, Ordering}, Arc, Mutex};
pub(crate) type RegistrationHook = Arc<
    dyn Fn(&HandlerRegistry, &RequestKey, &str, HandlerSet, Option<u64>) -> Result<()>
        + Send
        + Sync,
>;
struct CachedHandlers {
    node_handlers: Vec<(String, super::registry::AsyncHandler)>,
    work_async: super::registry::AsyncHandler,
    work_sync: super::registry::Handler,
    result_async: super::registry::AsyncHandler,
}
pub struct EngineTransport {
    registration_hook: Mutex<Option<RegistrationHook>>,
    fence_sequence: Arc<AtomicU64>,
    native_bindings: Option<Arc<NativeNetworkBindings>>,
    pub network: Arc<NativeTransport>,
    graph: String,
    subscribers:std::collections::BTreeMap<String,std::collections::BTreeMap<String,std::collections::BTreeSet<String>>>,
    preload_placements:std::collections::BTreeMap<String,std::collections::BTreeMap<String,std::collections::BTreeMap<String,String>>>,
    preload_directions:std::collections::BTreeMap<String,std::collections::BTreeMap<String,std::collections::BTreeMap<String,String>>>,
    nodes: Vec<String>,
    affinity_nodes:std::collections::HashSet<String>,
    engine: Mutex<Option<WeakControlFlowEngine>>,
    cached_handlers: parking_lot::RwLock<Option<Arc<CachedHandlers>>>,
}
impl EngineTransport {
    fn preload_destination(role:&str,endpoint:&crate::discovery::RoleMeta,placement:&str,direction:&str)->Result<Value> {
        let mut value=serde_json::to_value(endpoint).map_err(|e|Error::Protocol(e.to_string()))?;
        // Discovery's display `name` is not the graph's subscriber role. Carry
        // the declared routing key explicitly across the native MM boundary.
        value["role"]=Value::String(role.into());
        value["preload_placement"]=Value::String(placement.into());
        value["preload_direction"]=Value::String(direction.into());
        Ok(value)
    }
    async fn receive_registered_work(
        engine: &ControlFlowEngine, network: &NativeTransport, batch: WorkBatch,
    ) -> Result<()> {
        if let Some(context) = engine.context_for_request(&batch.request) {
            return engine.receive_context_work_async(context, batch).await;
        }
        if network.handlers.wait_retired_control(&Event::WorkBatch(batch)).await? {
            return Ok(());
        }
        Err(Error::Runtime("work request has no execution context".into()))
    }
    pub fn new(
        network: Arc<NativeTransport>,
        graph: String,
        plan: &CompiledGraph,
        role: &str,
    ) -> Arc<Self> {
        Arc::new(Self {
            registration_hook: Mutex::new(None),
            fence_sequence: Arc::new(AtomicU64::new(0)),
            native_bindings: None,
            network,
            graph,
            subscribers:plan.interface_nodes.iter().filter_map(|(node,definition)| {
                let parameters=definition.global_parameters.iter().filter_map(|p|p.get("name").and_then(Value::as_str))
                    .filter_map(|name|plan.parameter_subscriber_roles.get(name).map(|roles|(name.to_owned(),roles.clone()))).collect::<std::collections::BTreeMap<_,_>>();
                (!parameters.is_empty()).then_some((node.clone(),parameters))
            }).collect(),
            preload_placements:plan.interface_nodes.iter().map(|(node,definition)| {
                let placements=definition.global_parameters.iter().filter_map(|p|p.get("name").and_then(Value::as_str))
                    .map(|name|(name.to_owned(),plan.parameter_preload_placements(node,name))).collect();
                (node.clone(),placements)
            }).collect(),
            preload_directions:plan.interface_nodes.iter().map(|(node,definition)| {
                let directions=definition.global_parameters.iter().filter_map(|p|p.get("name").and_then(Value::as_str))
                    .map(|name|(name.to_owned(),plan.parameter_preload_directions(node,name))).collect();
                (node.clone(),directions)
            }).collect(),
            affinity_nodes:plan.interface_nodes.iter().filter(|(_,node)|node.load_balance.as_ref()
                .is_some_and(|info|matches!(info.name.as_str(),"KeyedLoadBalance"|"SessionLoadBalance")))
                .map(|(node,_)|node.clone()).collect(),
            nodes: plan
                .nodes()
                .into_iter()
                .filter(|node| role.is_empty() || node.split('.').next() == Some(role))
                .collect(),
            engine: Mutex::new(None),
            cached_handlers: parking_lot::RwLock::new(None),
        })
    }
    pub(crate) fn set_registration_hook(&self, hook: RegistrationHook) {
        let old = self.registration_hook.lock().unwrap().replace(hook);
        drop(old);
    }
    fn register_one(
        &self,
        registry: &HandlerRegistry,
        request: &RequestKey,
        node: &str,
        handlers: HandlerSet,
        generation: Option<u64>,
        hook: Option<&RegistrationHook>,
    ) -> Result<()> {
        match hook {
            Some(hook) => hook(registry, request, node, handlers, generation),
            None => registry.register(request, node, handlers, generation),
        }
    }
    fn build_cached_handlers(&self, engine_weak: &WeakControlFlowEngine) -> Arc<CachedHandlers> {
        let work_async: super::registry::AsyncHandler = {
            let work_engine = engine_weak.clone();
            let work_network = self.network.clone();
            Arc::new(move |event, _| {
                let engine = work_engine.clone();
                let network = work_network.clone();
                Box::pin(async move {
                    let engine = engine.upgrade().ok_or_else(|| {
                        Error::Runtime("work participant engine stopped".into())
                    })?;
                    if let Event::WorkBatch(batch) = event {
                        network.register_work_destinations(&batch.request, &batch.opened)?;
                        Self::receive_registered_work(&engine, &network, batch).await?;
                        Ok(Value::Null)
                    } else {
                        Err(Error::Protocol("expected work".into()))
                    }
                })
            })
        };
        let work_sync: super::registry::Handler = {
            let weak_sync = engine_weak.clone();
            let network_sync = self.network.clone();
            Arc::new(move |event, _| {
                let engine = weak_sync
                    .upgrade()
                    .ok_or_else(|| Error::Runtime("engine stopped".into()))?;
                if let Event::WorkBatch(value) = event {
                    network_sync.register_work_destinations(&value.request, &value.opened)?;
                    crate::support::task::block_on(Self::receive_registered_work(&engine, &network_sync, value.clone()))?;
                    Ok(Value::Null)
                } else {
                    Err(Error::Protocol("expected work".into()))
                }
            })
        };
        let result_async: super::registry::AsyncHandler = {
            let result_engine = engine_weak.clone();
            Arc::new(move |event, _| {
                let result_engine = result_engine.clone();
                Box::pin(async move {
                    let engine = result_engine
                        .upgrade()
                        .ok_or_else(|| Error::Runtime("engine stopped".into()))?;
                    if let Event::ResultEnvelope(value) = event {
                        engine.receive_result_async(value).await?;
                        Ok(Value::Null)
                    } else {
                        Err(Error::Protocol("expected result".into()))
                    }
                })
            })
        };
        let node_handlers = self
            .nodes
            .iter()
            .map(|node| {
                let weak_node = engine_weak.clone();
                let node_arc: Arc<str> = Arc::from(node.as_str());
                let handler: super::registry::AsyncHandler = Arc::new(move |event, work| {
                    let weak = weak_node.clone();
                    let node = node_arc.clone();
                    Box::pin(async move {
                        let engine = weak.upgrade().ok_or_else(|| Error::Runtime("engine stopped".into()))?;
                        engine.receive_owned_async(event, &node, work.as_deref()).await?;
                        Ok(Value::Null)
                    })
                });
                (node.clone(), handler)
            })
            .collect();
        Arc::new(CachedHandlers {
            node_handlers,
            work_async,
            work_sync,
            result_async,
        })
    }
    pub fn attach(self: &Arc<Self>, engine: &ControlFlowEngine) {
        let engine_weak = engine.downgrade();
        *self.engine.lock().unwrap() = Some(engine_weak.clone());
        *self.cached_handlers.write() = Some(self.build_cached_handlers(&engine_weak));
        let weak = Arc::downgrade(self);
        let cleanup = Arc::downgrade(self);
        self.network.register_engine_async(
            &self.graph,
            Arc::new(move |registry, request, node, graph, generation| {
                let weak=weak.clone();
                Box::pin(async move {
                    let adapter = weak.upgrade()
                        .ok_or_else(|| Error::Runtime("engine transport closed".into()))?;
                    let graph_call = adapter.network.graph_call(&request)?;
                    adapter.engine()?.bootstrap_remote_handler_prepared_async(
                        request.clone(), &node, &graph, graph_call.as_deref(), Fields::new(), None, true,
                    ).await?;
                    adapter.register_handlers(registry, &request, Some(generation))
                })
            }),
            Arc::new(move |request| {
                let cleanup = cleanup.clone();
                Box::pin(async move {
                    let adapter = cleanup
                        .upgrade()
                        .ok_or_else(|| Error::Runtime("engine transport closed".into()))?;
                    let engine = adapter.engine()?;
                    if let Some(context) = engine.context_for_request(&request) {
                        return context.complete_remote_physical().await
                            .ok_or_else(|| Error::Runtime("remote completion owner stopped".into()))?;
                    }
                    if adapter.network.handlers.wait_cleanup_confirmed(&request, &adapter.graph).await? {
                        Ok(())
                    } else {
                        Err(Error::Runtime("remote cleanup has no retained physical completion proof".into()))
                    }
                })
            }),
        );
    }
    fn engine(&self) -> Result<ControlFlowEngine> {
        self.engine
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|engine| engine.upgrade())
            .ok_or_else(|| Error::Runtime("execution engine closed".into()))
    }
    pub fn register_origin(&self, request: &RequestKey) -> Result<()> {
        self.network
            .bind_request(request, &self.graph, self.network.local_endpoint.clone())?;
        self.register_handlers(&self.network.handlers, request, None)
    }
    fn register_handlers(
        &self,
        registry: &HandlerRegistry,
        request: &RequestKey,
        generation: Option<u64>,
    ) -> Result<()> {
        let hook = self.registration_hook.lock().unwrap().clone();
        self.register_handlers_with_hook(registry, request, generation, hook.as_ref())
    }
    fn register_handlers_with_hook(
        &self, registry: &HandlerRegistry, request: &RequestKey,
        generation: Option<u64>, hook: Option<&RegistrationHook>,
    ) -> Result<()> {
        let weak = self
            .engine
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| Error::Runtime("execution engine unattached".into()))?;
        let engine = weak
            .upgrade()
            .ok_or_else(|| Error::Runtime("execution engine closed".into()))?;
        let context = engine.context_for_request(request);
        let handler_effects=if context.as_ref().is_some_and(|context|context.is_native_execution()) {
            crate::extensions::ExecutionContract::NATIVE
        }else{crate::extensions::ExecutionContract::UNVERIFIED};
        let identity = context
            .as_ref()
            .map_or(0, |context| Arc::as_ptr(context) as u64);
        let mut entries = if hook.is_none() {
            Some(Vec::with_capacity(self.nodes.len() + 2))
        } else {
            None
        };
        let cached = if let Some(cached) = self.cached_handlers.read().clone() {
            cached
        } else {
            let built = self.build_cached_handlers(&weak);
            *self.cached_handlers.write() = Some(built.clone());
            built
        };
        for (node, node_handler) in &cached.node_handlers {
            let mut handlers = HandlerSet {
                owner_identity: identity,
                execution_contract: Some(handler_effects),
                requires_work: true,
                ..Default::default()
            };
            for family in [
                MessageFamily::Data,
                MessageFamily::Settlement,
                MessageFamily::Lease,
            ] {
                handlers.async_handlers.insert(family, node_handler.clone());
            }
            handlers.async_handlers.insert(MessageFamily::Work, cached.work_async.clone());
            if let Some(batch) = entries.as_mut() {
                batch.push((node.clone(), handlers));
            } else {
                self.register_one(registry, request, node, handlers, generation, hook)?;
            }
        }
        let mut results = HandlerSet {
            owner_identity: identity,
            execution_contract: Some(handler_effects),
            ..Default::default()
        };
        results
            .async_handlers
            .insert(MessageFamily::Result, cached.result_async.clone());
        if let Some(batch) = entries.as_mut() {
            batch.push(("__result_owner__".to_owned(), results));
        } else {
            self.register_one(registry, request, "__result_owner__", results, generation, hook)?;
        }
        let mut work = HandlerSet {
            owner_identity: identity,
            execution_contract: Some(handler_effects),
            ..Default::default()
        };
        work.async_handlers
            .insert(MessageFamily::Work, cached.work_async.clone());
        work.handlers
            .insert(MessageFamily::Work, cached.work_sync.clone());
        if let Some(mut batch) = entries {
            batch.push(("__work_owner__".to_owned(), work));
            registry.register_many(request, batch, generation)?;
        } else {
            self.register_one(registry, request, "__work_owner__", work, generation, hook)?;
        }
        Ok(())
    }
}
impl ExecutionTransport for EngineTransport {
    fn execution_contract(&self)->crate::extensions::ExecutionContract {
        if self.native_bindings.is_some() {crate::extensions::ExecutionContract::NATIVE}
        else {crate::extensions::ExecutionContract::UNVERIFIED}
    }
    fn native_snapshot(self:Arc<Self>)->Result<Arc<dyn ExecutionTransport>> {
        if self.native_bindings.is_some() {return Ok(self);}
        if self.registration_hook.lock().unwrap().is_some() {return Err(Error::Protocol("native transport cannot export an unverified registration hook".into()));}
        let bindings=self.network.native_snapshot()?;
        Ok(Arc::new(Self {registration_hook:Mutex::new(None),fence_sequence:self.fence_sequence.clone(),native_bindings:Some(bindings),
            network:self.network.clone(),graph:self.graph.clone(),subscribers:self.subscribers.clone(),preload_placements:self.preload_placements.clone(),preload_directions:self.preload_directions.clone(),
            nodes:self.nodes.clone(),affinity_nodes:self.affinity_nodes.clone(),engine:Mutex::new(self.engine.lock().unwrap().clone()),
            cached_handlers: parking_lot::RwLock::new(self.cached_handlers.read().clone())}))
    }
    fn context_registration(self: Arc<Self>, graph_id: String) -> crate::execution::engine::ContextInitialization {
        use crate::execution::engine::{ContextInitialization, ContextInitializer};
        let hook = self.registration_hook.lock().unwrap().clone();
        let native = hook.is_none();
        let operation: ContextInitializer = Arc::new(move |context| {
            if graph_id != self.graph {
                return Err(Error::Protocol("execution graph mismatch".into()));
            }
            if let Some(bindings)=&self.native_bindings {
                let scope=self.network.handlers.native_scope(&context.request,bindings.admission.clone())?;
                context.retain_execution_constraint(Box::new(scope));
            }
            if context.remote {
                self.network.handlers.bind_graph(&context.request, &graph_id, None)?;
            } else {
                self.network.bind_request_graph_call(&context.request, &graph_id,
                    self.network.local_endpoint.clone(), Some(&context.graph_call))?;
            }
            self.register_handlers_with_hook(&self.network.handlers, &context.request, None, hook.as_ref())
        });
        if native { ContextInitialization::Native(operation) }
        else { ContextInitialization::Worker(operation) }
    }
    fn begin_remote_retirement(
        &self,
        request: &RequestKey,
    ) -> Result<Option<super::lifecycle::RetirementLease>> {
        self.network.handlers.begin_retiring(request).map(Some)
    }
    fn abort_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&super::lifecycle::RetirementLease>,
    ) {
        if let Some(lease) = lease {
            self.network.handlers.cancel_retiring(request, lease);
        }
    }
    fn finish_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&super::lifecycle::RetirementLease>,
    ) -> Result<()> {
        let retired = self.network.handlers.retire_request_confirmed(request, lease, &self.graph)?;
        if !retired.accepted {
            return Err(Error::Runtime(
                "remote retirement generation changed".into(),
            ));
        }
        self.network.drop_live_binding(request);
        Ok(())
    }
    fn register_remote(
        &self,
        context: &Arc<crate::execution::GraphCallContext>,
        graph_id: &str,
    ) -> Result<()> {
        if graph_id != self.graph {
            return Err(Error::Protocol("remote graph mismatch".into()));
        }
        self.network
            .handlers
            .bind_graph(&context.request, graph_id, None)?;
        self.register_handlers(&self.network.handlers, &context.request, None)
    }
    fn register_origin(
        &self,
        context: &Arc<crate::execution::GraphCallContext>,
        graph_id: &str,
    ) -> Result<()> {
        if graph_id != self.graph {
            return Err(Error::Protocol("origin graph mismatch".into()));
        }
        self.network.bind_request_graph_call(&context.request, graph_id,
            self.network.local_endpoint.clone(), Some(&context.graph_call))?;
        self.register_handlers(&self.network.handlers, &context.request, None)
    }

    fn start_destination(self: Arc<Self>, request: RequestKey, target: String)
        -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>> {
        let network = self.network.clone();let bindings=self.native_bindings.clone();
        Box::pin(async move {
            let endpoint=match bindings {Some(bindings)=>network.resolve_native(&request,&target,&bindings).await?,None=>network.resolve_async(&request,&target).await?};
            serde_json::to_string(&endpoint)
                .map_err(|error| Error::Protocol(error.to_string()))
        })
    }

    fn start_destinations(self: Arc<Self>, event:Event, target:String)
        -> super::network::TransportFuture<'static,Vec<String>> {
        let network=self.network.clone();let bindings=self.native_bindings.clone();
        Box::pin(async move {let endpoints=match bindings {Some(bindings)=>network.resolve_event_native(&event,&target,&bindings).await?,None=>network.resolve_event(&event,&target).await?};endpoints.into_iter()
            .map(|endpoint|serde_json::to_string(&endpoint).map_err(|e|Error::Protocol(e.to_string()))).collect()})
    }

    fn try_resolve_destination_sync(
        &self,
        event: &Event,
        target: &str,
    ) -> Result<Option<(String, crate::transport::Endpoint)>> {
        self.network
            .try_resolve_event_fast(event, target, self.native_bindings.as_deref())
    }
    fn try_resolve_destination_sync_batched(
        &self,
        event: &Event,
        target: &str,
        already_recorded: &mut std::collections::HashSet<(String, String)>,
    ) -> Result<Option<(String, crate::transport::Endpoint)>> {
        self.network.try_resolve_event_fast_batched(
            event,
            target,
            self.native_bindings.as_deref(),
            already_recorded,
        )
    }
    fn try_resolve_destination_sync_cached(
        &self,
        event: &Event,
        target: &str,
        already_recorded: &mut std::collections::HashSet<(String, String)>,
        single_replica_cache: &mut std::collections::HashMap<
            String,
            Option<(String, crate::transport::Endpoint, Option<String>)>,
        >,
    ) -> Result<Option<(String, crate::transport::Endpoint)>> {
        self.network.try_resolve_event_fast_cached(
            event,
            target,
            self.native_bindings.as_deref(),
            already_recorded,
            single_replica_cache,
        )
    }
    fn start_resolved_destinations(
        self: Arc<Self>,
        event: Event,
        target: String,
    ) -> super::network::TransportFuture<'static, Vec<(String, Option<crate::transport::Endpoint>)>> {
        let network = self.network.clone();
        let bindings = self.native_bindings.clone();
        Box::pin(async move {
            let resolved = network
                .resolve_event_with_addresses(&event, &target, bindings.as_deref())
                .await?;
            Ok(resolved
                .into_iter()
                .map(|(address, endpoint)| (address, Some(endpoint)))
                .collect())
        })
    }

    fn requires_destination_selection(&self,target:&str)->bool {self.affinity_nodes.contains(target)}

    fn has_route_metadata(&self, target: &str) -> bool {
        self.network.discovery.is_some() && self.subscribers.contains_key(target)
    }
    fn is_origin_endpoint(&self, request: &RequestKey, endpoint: &crate::transport::Endpoint) -> bool {
        self.network.is_origin_endpoint(request, endpoint)
    }
    fn register_work_destinations(&self, request: &RequestKey, opened: &[String]) -> Result<()> {
        self.network.register_work_destinations(request, opened)
    }
    fn start_route_metadata(self:Arc<Self>,mut event:Event,target:String)
        -> super::network::TransportFuture<'static,Event> {
        Box::pin(async move {
            if let Event::DataEvent(data)=&mut event {
                if let (Some(parameters),Some(registry))=(self.subscribers.get(&target),self.network.discovery.as_ref()) {
                    let target_role = target.split('.').next().unwrap_or("");
                    let payload_hints_meta = {
                        let mut meta = serde_json::Map::new();
                        if let Some(hints) = data
                            .payload
                            .get("cache_affinity_hints")
                            .or_else(|| data.framework_meta.get(crate::protocol::events::ROUTE_DECISION_HINTS))
                        {
                            meta.insert("cache_affinity_hints".into(), hints.clone());
                        }
                        if let Some(subs) = data.payload.get("parameter_subscriptions") {
                            meta.insert("parameter_subscriptions".into(), subs.clone());
                        }
                        (!meta.is_empty()).then_some(Value::Object(meta))
                    };
                    let mut explicit_by_param: std::collections::BTreeMap<
                        String,
                        crate::discovery::registry::ExplicitRoleSubscriptions,
                    > = std::collections::BTreeMap::new();
                    let mut roles_to_fetch: std::collections::BTreeSet<String> =
                        std::collections::BTreeSet::new();
                    for (name, roles) in parameters {
                        if let Some(explicit) =
                            crate::discovery::registry::extract_explicit_role_subscriptions(
                                payload_hints_meta.as_ref(),
                                name,
                                target_role,
                            )
                        {
                            for entry in explicit
                                .upstream
                                .iter()
                                .chain(explicit.downstream.iter())
                                .chain(explicit.peers.iter())
                            {
                                if entry.role != target_role {
                                    roles_to_fetch.insert(entry.role.clone());
                                }
                            }
                            explicit_by_param.insert(name.clone(), explicit);
                        } else {
                            for r in roles {
                                roles_to_fetch.insert(r.clone());
                            }
                        }
                    }
                    let mut inventory=registry.get_selected_roles_async(
                        roles_to_fetch.iter().map(String::as_str))
                        .await.map_err(|e|Error::Runtime(e.to_string()))?;
                    // Subscriber metadata describes resource destinations. Load reports
                    // belong to scheduling and may contain large per-pool inventories.
                    // This is an owned inventory: discovery retains its full reports.
                    for instances in inventory.values_mut() {
                        for endpoint in instances.values_mut() { endpoint.load=None; }
                    }
                    let mut subscribers=serde_json::Map::new();
                    let bound_destinations = self.network.work_destinations(&data.request);
                    let pinned_targets = crate::discovery::registry::extract_pinned_targets_map(
                        payload_hints_meta.as_ref(),
                    );
                    for (name,roles) in parameters {
                        if let Some(explicit) = explicit_by_param.get(name) {
                            let mut endpoints = Vec::new();
                            let mut resolve_entries =
                                |entries: &[crate::discovery::registry::ParameterSubscriptionTarget],
                                 direction: &str,
                                 default_placement: &str|
                                 -> Result<()> {
                                    for item in entries {
                                        if item.role == target_role {
                                            continue;
                                        }
                                        let role_instances: Vec<&crate::discovery::RoleMeta> =
                                            inventory
                                                .get(&item.role)
                                                .into_iter()
                                                .flat_map(|instances| instances.values())
                                                .collect();
                                        let mut filtered: Vec<&crate::discovery::RoleMeta> =
                                            {
                                                let bound_for_role: Vec<&crate::transport::Endpoint> =
                                                    bound_destinations
                                                        .iter()
                                                        .filter(|(node, _)| {
                                                            node.split('.').next()
                                                                == Some(item.role.as_str())
                                                        })
                                                        .map(|(_, endpoint)| endpoint)
                                                        .collect();
                                                if !bound_for_role.is_empty() {
                                                    role_instances
                                                        .iter()
                                                        .copied()
                                                        .filter(|meta| {
                                                            bound_for_role.iter().any(|bound| {
                                                                bound.ip == meta.ip
                                                                    && bound.port.as_i64()
                                                                        == Some(meta.port)
                                                                    && (bound.boot_id.is_empty()
                                                                        || bound.boot_id
                                                                            == meta.boot_id)
                                                            })
                                                        })
                                                        .collect()
                                                } else {
                                                    Vec::new()
                                                }
                                            };
                                        if filtered.is_empty() {
                                            if let Some(pin_inst) = item.instance_id.as_deref() {
                                                filtered = role_instances
                                                    .iter()
                                                    .copied()
                                                    .filter(|meta| {
                                                        meta.instance_id == pin_inst
                                                            && item
                                                                .boot_id
                                                                .as_deref()
                                                                .is_none_or(|b| b.is_empty() || meta.boot_id == b)
                                                    })
                                                    .collect();
                                            }
                                        }
                                        if filtered.is_empty() {
                                            if let Some(pin_ip) = item.ip.as_deref() {
                                                filtered = role_instances
                                                    .iter()
                                                    .copied()
                                                    .filter(|meta| {
                                                        meta.ip == pin_ip
                                                            && item.port.is_none_or(|p| meta.port == p)
                                                            && item
                                                                .boot_id
                                                                .as_deref()
                                                                .is_none_or(|b| b.is_empty() || meta.boot_id == b)
                                                    })
                                                    .collect();
                                            }
                                        }
                                        if filtered.is_empty() {
                                            if let Some((pin_inst, pin_boot, _)) =
                                                pinned_targets.as_ref().and_then(|map| map.get(&item.role))
                                            {
                                                filtered = role_instances
                                                    .iter()
                                                    .copied()
                                                    .filter(|meta| {
                                                        meta.instance_id == *pin_inst
                                                            && (pin_boot.is_empty()
                                                                || meta.boot_id == *pin_boot)
                                                    })
                                                    .collect();
                                            }
                                        }
                                        let explicit_pin = item.instance_id.is_some()
                                            || item.ip.is_some()
                                            || pinned_targets
                                                .as_ref()
                                                .and_then(|map| map.get(&item.role))
                                                .is_some();
                                        let selected = if filtered.is_empty() && !explicit_pin {
                                            role_instances
                                        } else {
                                            filtered
                                        };
                                        let placement = item
                                            .placement
                                            .as_deref()
                                            .unwrap_or(default_placement);
                                        for endpoint in selected {
                                            let value = Self::preload_destination(
                                                &item.role, endpoint, placement, direction,
                                            )?;
                                            endpoints.push(value);
                                        }
                                    }
                                    Ok(())
                                };
                            resolve_entries(&explicit.downstream, "forward", "highest")?;
                            resolve_entries(&explicit.upstream, "reverse", "below_l1")?;
                            resolve_entries(&explicit.peers, "peer", "highest")?;
                            subscribers.insert(name.clone(), Value::Array(endpoints));
                            continue;
                        }
                        let active_roles = crate::discovery::registry::extract_active_parameter_roles(
                            payload_hints_meta.as_ref(),
                            name,
                        );
                        let mut endpoints=Vec::new();
                        for role in roles {
                            if role == target_role {
                                continue;
                            }
                            if let Some(dir_map) = self.preload_directions.get(&target).and_then(|p| p.get(name)) {
                                if !dir_map.contains_key(role) {
                                    continue;
                                }
                            }
                            if let Some(active) = active_roles.as_ref() {
                                if !active.contains(role) {
                                    continue;
                                }
                            }
                            let bound_for_role: Vec<&crate::transport::Endpoint> = bound_destinations
                                .iter()
                                .filter(|(node, _)| node.split('.').next() == Some(role.as_str()))
                                .map(|(_, endpoint)| endpoint)
                                .collect();
                            let role_instances: Vec<&crate::discovery::RoleMeta> = inventory
                                .get(role)
                                .into_iter()
                                .flat_map(|instances| instances.values())
                                .collect();
                            let mut filtered: Vec<&crate::discovery::RoleMeta> = if !bound_for_role.is_empty() {
                                role_instances
                                    .iter()
                                    .copied()
                                    .filter(|meta| {
                                        bound_for_role.iter().any(|bound| {
                                            bound.ip == meta.ip
                                                && bound.port.as_i64() == Some(meta.port)
                                                && (bound.boot_id.is_empty() || bound.boot_id == meta.boot_id)
                                        })
                                    })
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            if filtered.is_empty() {
                                if let Some((pin_inst, pin_boot, _)) =
                                    pinned_targets.as_ref().and_then(|map| map.get(role))
                                {
                                    filtered = role_instances
                                        .iter()
                                        .copied()
                                        .filter(|meta| {
                                            meta.instance_id == *pin_inst
                                                && (pin_boot.is_empty() || meta.boot_id == *pin_boot)
                                        })
                                        .collect();
                                }
                            }
                            let explicit_pin = pinned_targets
                                .as_ref()
                                .and_then(|map| map.get(role))
                                .is_some();
                            let selected = if filtered.is_empty() && !explicit_pin {
                                role_instances
                            } else {
                                filtered
                            };
                            for endpoint in selected {
                                let placement=self.preload_placements.get(&target).and_then(|p|p.get(name)).and_then(|p|p.get(role)).map(String::as_str).unwrap_or("highest");
                                let direction=self.preload_directions.get(&target).and_then(|p|p.get(name)).and_then(|p|p.get(role)).map(String::as_str).unwrap_or("peer");
                                let value=Self::preload_destination(role,endpoint,placement,direction)?;
                                endpoints.push(value);
                            }
                        }
                        subscribers.insert(name.clone(),Value::Array(endpoints));
                    }
                    data.framework_meta.insert("global_parameter_subscribers".into(),Value::Object(subscribers));
                }
            }
            Ok(event)
        })
    }

    fn start_delivery(
        self: Arc<Self>,
        event: Event,
        target: String,
        work_id: Option<String>,
        context: Arc<crate::execution::GraphCallContext>,
    ) -> crate::execution::registry::ForwardFuture {
        self.start_delivery_resolved(event, target, work_id, None, context)
    }

    fn start_delivery_resolved(
        self: Arc<Self>,
        event: Event,
        target: String,
        work_id: Option<String>,
        endpoint: Option<crate::transport::Endpoint>,
        context: Arc<crate::execution::GraphCallContext>,
    ) -> crate::execution::registry::ForwardFuture {
        let network = self.network.clone();
        let native = self.native_bindings.is_some();
        Box::pin(async move {
            match work_id {
                Some(work_id) => {
                    let downstream_wait = context.downstream_wait_counter();
                    let endpoint = match endpoint {
                        Some(endpoint) => endpoint,
                        None => super::network::NativeTransport::prepared_endpoint(&work_id)?,
                    };
                    network
                        .send_engine_with_wait_async(&event, &target, &endpoint, Some(&work_id), native, downstream_wait)
                        .await
                }
                None => {
                    if native {network.deliver_local_native_async(event,&target,&context).await}
                    else {network.deliver_local_registered_async(event,&target,&context).await}
                }
            }
        })
    }


    fn start_publish_result(
        self: Arc<Self>,
        event: ResultEnvelope,
    ) -> crate::execution::registry::ForwardFuture {
        let network = self.network.clone();let native=self.native_bindings.is_some();
        Box::pin(async move {
            let endpoint = network.result_owner_shared(&event.request)?;
            let event=Event::ResultEnvelope(event);
            if native && endpoint.same_process(&network.local_endpoint) {
                return network
                    .send_local_control_owned_async(event, "__result_owner__")
                    .await;
            }
            network
                .send_engine_async(&event, "__result_owner__", &endpoint, None, native)
                .await
        })
    }
    fn start_publish_work(self: Arc<Self>, event: WorkBatch) -> crate::execution::registry::ForwardFuture {
        let network = self.network.clone();let native=self.native_bindings.is_some();
        Box::pin(async move {
            let endpoint = network.result_owner_shared(&event.request)?;
            let event = Event::WorkBatch(event);
            if native && endpoint.same_process(&network.local_endpoint) {
                return network
                    .send_local_control_owned_async(event, "__work_owner__")
                    .await;
            }
            network
                .send_engine_async(
                    &event,
                    "__work_owner__",
                    &endpoint,
                    None,
                    native,
                )
                .await
        })
    }

    fn start_flush(self: Arc<Self>, request: RequestKey) -> crate::execution::registry::ForwardFuture {
        let network = self.network.clone();
        Box::pin(async move {
            network.flush_async(&request).await;
            network.handlers.wait_ingress(&request).await;
            Ok(())
        })
    }
    fn start_flush_remote_retirement(self: Arc<Self>, request: RequestKey) -> crate::execution::registry::ForwardFuture {
        let network = self.network.clone();
        Box::pin(async move {
            network.flush_retirement_async(&request).await;
            network.handlers.wait_ingress(&request).await;
            Ok(())
        })
    }


    fn start_begin_closing(self: Arc<Self>, request: RequestKey, status: TerminalStatus) -> crate::execution::registry::ForwardFuture {
        let network = self.network.clone();
        Box::pin(async move {
        network
            .handlers
            .mark_participant_status(&request, status)?;
        network.wake_capacity_waiters();
        network.handlers.begin_closing(&request)

        })
    }


    fn start_fence(
        self: Arc<Self>,
        request: RequestKey,
        status: TerminalStatus,
        reason: String,
    ) -> crate::execution::registry::ForwardFuture {
        let network = self.network.clone();let native=self.native_bindings.is_some();
        let sequence = self.fence_sequence.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move {
            // install_fence published the authoritative local status before
            // scheduling this operation. A captured FAILED remote fence may
            // dispatch after the owner has promoted that status to CANCELLED.
            network.wake_capacity_waiters();
            let mut destinations = network.work_destinations(&request);
            destinations.sort_by(|(left_node, left_endpoint), (right_node, right_endpoint)| {
                (left_node, left_endpoint.process_key())
                    .cmp(&(right_node, right_endpoint.process_key()))
            });
            let mut operations = Vec::new();
            for (node, endpoint) in destinations {
                if endpoint.process_key() != network.local_endpoint.process_key() {
                    let network = network.clone();
                    let request = request.clone();
                    let reason = reason.clone();
                    let target = node.clone();
                    // New Work can require another fence even at the same terminal status.
                    // Each notification owns a distinct physical acknowledgement.
                    let operation = Box::pin(async move {
                        let message_id = serde_json::to_string(&(
                            "fence",
                            sequence,
                            status,
                            &node,
                            endpoint.process_key(),
                        ))
                        .map_err(|error| Error::Protocol(error.to_string()))?;
                        let batch = Event::WorkBatch(WorkBatch {
                            request,
                            message_id,
                            opened: vec![],
                            closed: vec![],
                            terminal_status: Some(status),
                            reason,
                        });
                        network
                            .send_engine_async(&batch, &node, &endpoint, None, native)
                            .await
                    })
                        as crate::execution::registry::ForwardFuture;
                    operations.push((target, operation));
                }
            }
            join_fences(operations).await
        })
    }
    fn start_mark_terminal(self: Arc<Self>, request: RequestKey, status: TerminalStatus) -> crate::execution::registry::ForwardFuture {
        let network = self.network.clone();
        Box::pin(async move {
        network
            .handlers
            .mark_terminal_status(&request, status)?;
        network.wake_capacity_waiters();
        network.handlers.begin_closing(&request)?;
        // Causal Work has settled. Keep the owner's terminal fence pending
        // until every participating process retires its actual native resources;
        // an idle TTL is recovery, not successful request completion.
        let mut seen = std::collections::HashSet::new();
        let mut operations = Vec::new();
        for endpoint in network.peers(&request) {
            let key = endpoint.process_key();
            if key == network.local_endpoint.process_key() || !seen.insert(key.clone()) {continue;}
            let peer = network.clone();let request = request.clone();
            operations.push((format!("{key:?}"), Box::pin(async move {
                peer.cleanup_peer_async(&request, &endpoint).await
            }) as crate::execution::registry::ForwardFuture));
        }
        join_fences(operations).await?;
        network.handlers.mark_terminal(&request, Some(status))

        })
    }

    fn publish_terminal_status(&self, request: &RequestKey, status: TerminalStatus) -> Result<()> {
        self.network.handlers.mark_participant_status(request, status)
    }
    fn discard_request_handlers(&self, request: &RequestKey) -> Result<()> {
        self.network.handlers.discard_business_handlers(request);
        Ok(())
    }
    fn cleanup_request(&self, request: &RequestKey) -> Result<()> {
        self.network.cleanup_request(request)
    }
    fn abort_registration(&self, context: &Arc<crate::execution::GraphCallContext>) -> Result<()> {
        self.network.handlers.abort_context_registration(
            &context.request,
            &self.graph,
            Arc::as_ptr(context) as u64,
        );
        if self.network.handlers.graph_id(&context.request).is_none() {
            self.network.drop_live_binding(&context.request);
        }
        Ok(())
    }
}
/// Poll every fence independently and retain failed and pending siblings. A
/// Stage ACK may require a Sink fence which has not received its ACK yet.
async fn join_fences(
    operations: Vec<(String, crate::execution::registry::ForwardFuture)>,
) -> Result<()> {
    use std::task::Poll;
    let mut operations: Vec<_> = operations
        .into_iter()
        .map(|(target, operation)| {
            (
                target,
                Some(Box::pin(crate::support::task::catch_result(
                    operation,
                    "remote fence panicked",
                ))
                    as crate::execution::registry::ForwardFuture),
            )
        })
        .collect();
    let mut failures = Vec::new();
    std::future::poll_fn(|cx| {
        for (target, operation) in &mut operations {
            if let Some(future) = operation.as_mut() {
                if let Poll::Ready(result) = future.as_mut().poll(cx) {
                    *operation = None;
                    if let Err(error) = result {
                        failures.push((target.clone(), error));
                    }
                }
            }
        }
        if operations.iter().all(|(_, operation)| operation.is_none()) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    match failures.len() {
        0 => Ok(()),
        1 => {
            let (target,error)=failures.pop().unwrap();
            Err(Error::Runtime(format!("remote fence failed at {target}: {error}")))
        },
        _ => Err(Error::Runtime(format!(
            "remote fences failed: {}",
            failures
                .into_iter()
                .map(|(target, error)| format!("{target}: {error}"))
                .collect::<Vec<_>>()
                .join("; ")
        ))),
    }
}


#[cfg(test)]
mod fence_tests {
    #[test]
    fn preload_destination_carries_graph_role_separately_from_discovery_display_name() {
        let endpoint:crate::discovery::RoleMeta=serde_json::from_value(serde_json::json!({
            "name":"display-label","ip":"127.0.0.1","port":18001,
            "instance_id":"replica","dp_size":1,
            "memory_manager":{"ip":"127.0.0.2","port":18002,"ipc_path":"/tmp/mm"}
        })).unwrap();
        let original=serde_json::to_value(&endpoint).unwrap();
        assert!(original.get("role").is_none());
        for (role,placement,direction) in [("stage_a","highest","forward"),("stage_b","below_l1","reverse"),("stage_c","highest","peer")] {
            let wire=super::EngineTransport::preload_destination(role,&endpoint,placement,direction).unwrap();
            assert_eq!(wire["role"],role);
            assert_eq!(wire["name"],"display-label");
            assert_eq!(wire["preload_placement"],placement);
            assert_eq!(wire["preload_direction"],direction);
            assert_eq!(wire["memory_manager"],original["memory_manager"]);
            assert_eq!(wire["instance_id"],original["instance_id"]);
        }
        assert_eq!(serde_json::to_value(endpoint).unwrap(),original);
    }

    #[test]
    fn start_route_metadata_resolves_pinned_reverse_upstream_by_id_or_ip_without_broadcast() {
        use crate::discovery::{RegistryConfig, ServiceRegistry};
        use crate::graph::compiler::compile_graph;
        use crate::graph::model::{Dependency, Node, StructuredGraph};
        use crate::protocol::{DataEvent, Event, EventFields, RequestKey, TokenPath};
        use crate::transport::{
            network::NativeTransport,
            registry::HandlerRegistry,
            Endpoint,
        };
        use serde_json::Map;

        struct RedisGuard(std::process::Child);
        impl Drop for RedisGuard {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let child = std::process::Command::new("redis-server")
            .args([
                "--port",
                &port.to_string(),
                "--save",
                "",
                "--appendonly",
                "no",
                "--bind",
                "127.0.0.1",
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("redis-server must be available on PATH");
        let _guard = RedisGuard(child);
        let url = format!("redis://127.0.0.1:{port}/0");
        let mut ready = false;
        for _ in 0..50 {
            if let Ok(probe) = ServiceRegistry::new(RegistryConfig::new(
                "probe",
                "127.0.0.1",
                19001,
                1,
                &url,
            )) {
                if probe.set_kv("probe:ea", "1", 5) {
                    ready = true;
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(ready, "ephemeral redis-server failed to start");

        let mk_reg = |role: &str, ip: &str, rport: i64, boot: &str, mm_port: i64| {
            let mut cfg = RegistryConfig::new(role, ip, rport, 1, &url);
            cfg.boot_id = boot.into();
            cfg.memory_manager_port = Some(mm_port);
            let reg = ServiceRegistry::new(cfg).unwrap();
            reg.heartbeat().unwrap();
            reg
        };
        let short_a = mk_reg("llm_prefill", "10.3.0.1", 23001, "boot-sa", 33001);
        let _short_b = mk_reg("llm_prefill", "10.3.0.2", 23002, "boot-sb", 33002);
        let _dec = mk_reg("llm", "10.3.0.9", 23009, "boot-dec", 33009);
        let mut sender_cfg = RegistryConfig::new("entry", "127.0.0.1", 23000, 1, &url);
        sender_cfg.query_interval = 0.0;
        let sender_reg = ServiceRegistry::new(sender_cfg).unwrap();

        let gp = vec![json!({
            "name": "kv_cache",
            "params": {
                "topology": {
                    "llm_prefill": { "upstream": [], "downstream": ["llm"] },
                    "llm_prefill_long": { "upstream": ["llm_prefill"], "downstream": ["llm"] },
                    "llm": { "upstream": ["llm_prefill", "llm_prefill_long"], "downstream": [] }
                }
            }
        })];
        let start = Node::graph_call("entry", "run", vec![vec![Dependency::external("req")]]);
        let mut short_node = Node::interface(
            "llm_prefill",
            "generate",
            vec![vec![Dependency::new("entry.graph_call.run", "req", "req")]],
        );
        short_node.global_parameters = gp.clone();
        let mut long_node = Node::interface(
            "llm_prefill_long",
            "generate",
            vec![vec![Dependency::new("entry.graph_call.run", "req", "req")]],
        );
        long_node.global_parameters = gp.clone();
        let mut dec_node = Node::interface(
            "llm",
            "generate",
            vec![
                vec![Dependency::new("llm_prefill.interface.generate", "out", "out")],
                vec![Dependency::new("llm_prefill_long.interface.generate", "out", "out")],
            ],
        );
        dec_node.global_parameters = gp;
        let mut graph = StructuredGraph::default();
        graph.add_graph_call(start);
        for node in [short_node, long_node, dec_node] {
            graph.add_interface(node);
        }
        let plan = compile_graph(&graph).unwrap();
        let local = Endpoint {
            role: "entry".into(),
            instance_id: "entry-0".into(),
            ip: "127.0.0.1".into(),
            port: 23000.into(),
            boot_id: "boot-entry".into(),
            ipc_path: String::new(),
            dp_idx: None,
        };
        let network = Arc::new(
            NativeTransport::new(
                local,
                Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
                Arc::new(|_, _| Err(Error::Runtime("unused route resolver".into()))),
                Duration::from_secs(1),
            )
            .unwrap()
            .with_discovery(sender_reg),
        );
        let adapter = EngineTransport::new(network, "run".into(), &plan, "entry");

        let run_meta = |upstream_target: Value| -> Vec<Value> {
            let mut payload_map = Map::new();
            payload_map.insert(
                "cache_affinity_hints".into(),
                json!({
                    "parameter_subscriptions": {
                        "kv_cache": {
                            "llm_prefill_long": {
                                "upstream": [upstream_target],
                                "downstream": [{ "role": "llm", "ip": "10.3.0.9", "port": 23009, "boot_id": "boot-dec" }],
                                "peers": []
                            }
                        }
                    }
                }),
            );
            let event = Event::DataEvent(DataEvent {
                request: RequestKey::new("sess-ea", "gc-ea").unwrap(),
                event_id: "e1".into(),
                delivery_id: "d1".into(),
                activation_id: "a1".into(),
                source_node: "entry.interface.cache_route".into(),
                target_node: "llm_prefill_long.interface.generate".into(),
                route_id: "r1".into(),
                group_id: "g1".into(),
                slot_id: "s1".into(),
                path: TokenPath::default(),
                payload: EventFields::from(payload_map),
                order_lane_id: String::new(),
                predecessor_delivery_id: None,
                order_event_id: None,
                broadcast_ordinal: 0u64.into(),
                lease_id: None,
                user_meta: EventFields::default(),
                framework_meta: Map::new(),
                inline_settlements: Vec::new(),
                inline_lease_seals: Vec::new(),
                inline_lease_memberships: Vec::new(),
                inline_order_memberships: Vec::new(),
                inline_work_batch: None,
            });
            let resolved = omni_native_runtime::task::block_on(
                adapter.clone().start_route_metadata(event, "llm_prefill_long.interface.generate".into()),
            )
            .unwrap();
            let Event::DataEvent(out) = resolved else {
                panic!("expected DataEvent");
            };
            out.framework_meta
                .get("global_parameter_subscribers")
                .and_then(|v| v.get("kv_cache"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
        };

        let subs_by_ip = run_meta(json!({
            "role": "llm_prefill",
            "ip": "10.3.0.2",
            "port": 23002,
            "boot_id": "boot-sb",
            "placement": "below_l1"
        }));
        let reverse_by_ip: Vec<&Value> = subs_by_ip
            .iter()
            .filter(|entry| entry["preload_direction"] == "reverse")
            .collect();
        assert_eq!(reverse_by_ip.len(), 1);
        assert_eq!(reverse_by_ip[0]["role"], "llm_prefill");
        assert_eq!(reverse_by_ip[0]["preload_placement"], "below_l1");
        assert_eq!(reverse_by_ip[0]["memory_manager"]["ip"], "10.3.0.2");
        assert_eq!(reverse_by_ip[0]["memory_manager"]["port"], 33002);

        short_a.stop().unwrap();
        let subs_missing = run_meta(json!({
            "role": "llm_prefill",
            "ip": "10.3.0.1",
            "port": 23001,
            "boot_id": "boot-sa",
            "placement": "below_l1"
        }));
        assert!(
            subs_missing
                .iter()
                .all(|entry| entry["preload_direction"] != "reverse"),
            "offline pinned reverse target must not broadcast to other short-prefill replicas"
        );
    }
    use super::*;
    use crate::support::promise::{promise, Promise, Resolver};
    use crate::transport::{
        delivery::AttemptPolicy,
        network::{SdkBoundary, TransportFuture},
            Endpoint,
    };
    use serde_json::json;
    use std::{
        future::Future,
        pin::Pin,
        task::{Context, Poll, Wake, Waker},
        time::Duration,
    };
    struct ThreadWake(std::thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    struct Boundary {
        calls: Mutex<Vec<String>>,
        stage_ready: Mutex<Option<Resolver<()>>>,
        stage_wait: Mutex<Option<Promise<()>>>,
        sink_wait: Mutex<Option<Promise<Result<Value>>>>,
        fail_stage: bool,
        expected_status: TerminalStatus,
    }
    impl SdkBoundary for Boundary {
        fn request(&self, _: &Endpoint, _: &str, _: Value, _: Duration) -> Result<Value> {
            panic!("fences must use the asynchronous RPC boundary")
        }
        fn request_async<'a>(
            &'a self,
            endpoint: &'a Endpoint,
            path: &'a str,
            wire: Value,
            _: Duration,
        ) -> TransportFuture<'a, Value> {
            Box::pin(async move {
                let cleanup = path == "/_control_flow_cleanup_";
                let node = if cleanup {endpoint.role.as_str()} else {wire["target_node"].as_str().unwrap()};
                self.calls.lock().unwrap().push(node.into());
                if cleanup {
                    assert_eq!(wire["target_boot_id"], endpoint.boot_id);
                    assert_eq!(wire["graph_id"], "graph");
                } else {
                    assert_eq!(wire["family"], json!("work"));
                    assert_eq!(wire["body"]["terminal_status"], json!(self.expected_status));
                }
                if node == "a_stage.interface.produce" {
                    if self.fail_stage {
                        return Err(Error::RpcConnection("stage fence failed".into()));
                    }
                    let pending = self.stage_wait.lock().unwrap().take().unwrap();
                    pending.await.ok_or_else(|| {
                        Error::Runtime("stage fence dependency disappeared".into())
                    })?;
                } else {
                    assert_eq!(node, "z_sink.interface.consume");
                    let ready = self.stage_ready.lock().unwrap().take().unwrap();
                    ready.resolve(());
                    let pending = self.sink_wait.lock().unwrap().take();
                    if let Some(pending) = pending {
                        return pending.await.unwrap_or_else(|| {
                            Err(Error::Runtime("sink fence owner disappeared".into()))
                        });
                    }
                }
                Ok(json!({}))
            })
        }
        fn policy(&self, _: &str) -> Result<AttemptPolicy> {
            Ok(AttemptPolicy::default())
        }
        fn control_timeout(&self) -> Result<Duration> {
            Ok(Duration::from_secs(1))
        }
        fn clock(&self) -> Result<f64> {
            Ok(0.0)
        }
        fn wait_capacity(&self, _: &RequestKey, _: Duration) -> Result<()> {
            panic!("fence fixture must not retry capacity")
        }
    }
    fn endpoint(name: &str) -> Endpoint {
        Endpoint {
            role: name.into(),
            instance_id: name.into(),
            boot_id: format!("{name}-boot"),
            ip: "127.0.0.1".into(),
            port: 1.into(),
            ipc_path: String::new(),
            dp_idx: None,
        }
    }
    #[test]
    fn admitted_work_in_retirement_gap_waits_for_physical_registry_cas() {
        use crate::support::task::block_on as wait;
        use crate::{execution::{EngineOptions, ForwardRegistry},
            graph::{compiler::compile_graph, model::{StructuredGraph, Node, Dependency}}};
        let (adapter, _, request) = fixture(false, None);
        let mut graph = StructuredGraph::default();
        graph.add_graph_call(Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]));
        let engine = ControlFlowEngine::new(Arc::new(compile_graph(&graph).unwrap()),
            ForwardRegistry::new(), EngineOptions::default(), None).unwrap();
        let batch = WorkBatch {request: request.clone(), message_id: "late-fence".into(),
            opened: vec![], closed: vec![], terminal_status: Some(TerminalStatus::Cancelled), reason: "stop".into()};
        // Missing execution state without a retirement owner is still an error.
        assert!(matches!(wait(EngineTransport::receive_registered_work(&engine, &adapter.network, batch.clone())),
            Err(Error::Runtime(_))));
        let lease = adapter.network.handlers.begin_retiring(&request).unwrap();
        let mut waiting = Box::pin(EngineTransport::receive_registered_work(&engine, &adapter.network, batch.clone()));
        struct Noop;
        impl std::task::Wake for Noop { fn wake(self: Arc<Self>) {} }
        let waker = std::task::Waker::from(Arc::new(Noop));
        assert!(std::future::Future::poll(waiting.as_mut(), &mut std::task::Context::from_waker(&waker)).is_pending());
        adapter.network.handlers.mark_participant_status(&request, TerminalStatus::Cancelled).unwrap();
        assert!(adapter.network.handlers.retire_request_cas(&request, Some(&lease)).unwrap().accepted);
        wait(waiting).unwrap();
        wait(engine.close()).unwrap();
    }

    fn fixture(
        fail_stage: bool,
        sink_wait: Option<Promise<Result<Value>>>,
    ) -> (Arc<EngineTransport>, Arc<Boundary>, RequestKey) {
        fixture_for_status(fail_stage, sink_wait, TerminalStatus::Cancelled)
    }
    fn fixture_for_status(
        fail_stage: bool,
        sink_wait: Option<Promise<Result<Value>>>,
        expected_status: TerminalStatus,
    ) -> (Arc<EngineTransport>, Arc<Boundary>, RequestKey) {
        let local = endpoint("owner");
        let request = RequestKey::new("fence", "dependency").unwrap();
        let handlers = Arc::new(
            HandlerRegistry::new(Duration::from_secs(60)).unwrap(),
        );
        let network = Arc::new(
            NativeTransport::new(
                local.clone(),
                handlers,
                Arc::new(|_, _| Err(Error::Runtime("unused route resolver".into()))),
                Duration::from_secs(1),
            )
            .unwrap(),
        );
        network.bind_request(&request, "graph", local).unwrap();
        for node in ["a_stage.interface.produce", "z_sink.interface.consume"] {
            let address = serde_json::to_string(&endpoint(node)).unwrap();
            network
                .register_work_destinations(
                    &request,
                    &[json!([node, address, "delivery", "work"]).to_string()],
                )
                .unwrap();
        }
        let (stage_ready, stage_wait) = promise();
        let boundary = Arc::new(Boundary {
            calls: Default::default(),
            stage_ready: Mutex::new(Some(stage_ready)),
            stage_wait: Mutex::new(Some(stage_wait)),
            sink_wait: Mutex::new(sink_wait),
            fail_stage,
            expected_status,
        });
        network.set_sdk_boundary(boundary.clone()).unwrap();
        (
            Arc::new(EngineTransport {
                fence_sequence: Arc::new(AtomicU64::new(0)),
            native_bindings: None,
                registration_hook: Default::default(),
                network,
                graph: "graph".into(),
                subscribers:Default::default(),preload_placements:Default::default(),preload_directions:Default::default(),
                affinity_nodes:Default::default(),
                nodes: vec![],
                engine: Default::default(),
                cached_handlers: parking_lot::RwLock::new(None),
            }),
            boundary,
            request,
        )
    }
    #[test]
    fn successful_terminal_joins_remote_native_cleanup_without_idle_ttl() {
        let (adapter, boundary, request) = fixture(false, None);
        crate::support::task::block_on(adapter.clone().start_mark_terminal(
            request.clone(), TerminalStatus::Succeeded)).unwrap();
        let mut calls = boundary.calls.lock().unwrap().clone();calls.sort();
        assert_eq!(calls, ["a_stage.interface.produce", "z_sink.interface.consume"]);
        assert!(adapter.network.handlers.is_terminal(&request));
    }

    #[test]
    fn terminal_cleanup_failure_still_joins_other_peer_fences() {
        let (release, sink_wait) = promise();
        let (adapter, boundary, request) = fixture(true, Some(sink_wait));
        let mut operation = adapter.clone().start_mark_terminal(request.clone(), TerminalStatus::Succeeded);
        let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        assert!(operation.as_mut().poll(&mut cx).is_pending());
        assert_eq!(boundary.calls.lock().unwrap().len(), 2);
        assert!(!adapter.network.handlers.is_terminal(&request));
        release.resolve(Ok(json!({})));
        assert!(crate::support::task::block_on(operation).is_err());
        assert!(!adapter.network.handlers.is_terminal(&request));
    }

    #[test]
    fn stage_fence_ack_can_depend_on_later_sink_fence_start() {
        let (adapter, boundary, request) = fixture(false, None);
        crate::support::task::block_on(
            adapter
                .clone().start_fence(request.clone(), TerminalStatus::Cancelled, "cancel".into()),
        )
        .unwrap();
        assert_eq!(
            *boundary.calls.lock().unwrap(),
            ["a_stage.interface.produce", "z_sink.interface.consume"]
        );
        assert_eq!(adapter.network.outbound_count(Some(&request)), 0);
    }
    #[test]
    fn failed_fence_keeps_sibling_physical_ack_and_all_errors() {
        let (release, sink_wait) = promise();
        let (adapter, boundary, request) = fixture(true, Some(sink_wait));
        let mut operation = adapter
            .clone().start_fence(request.clone(), TerminalStatus::Cancelled, "cancel".into());
        let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        assert!(operation.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            *boundary.calls.lock().unwrap(),
            ["a_stage.interface.produce", "z_sink.interface.consume"]
        );
        assert_eq!(
            adapter.network.outbound_count(Some(&request)),
            1,
            "failed Stage must retain Sink physical ACK"
        );
        release.resolve(Err(Error::RpcConnection("sink fence failed".into())));
        let Poll::Ready(Err(error)) = Pin::new(&mut operation).poll(&mut cx) else {
            panic!("all fence completions must be observed")
        };
        assert!(error.to_string().contains("stage fence failed"));
        assert!(error.to_string().contains("sink fence failed"));
        assert_eq!(adapter.network.outbound_count(Some(&request)), 0);
    }

    #[test]
    fn delayed_failed_fence_keeps_cancelled_origin_and_remote_physical_ack() {
        let (release, sink_wait) = promise();
        let (adapter, boundary, request) =
            fixture_for_status(false, Some(sink_wait), TerminalStatus::Failed);
        adapter
            .publish_terminal_status(&request, TerminalStatus::Failed)
            .unwrap();
        let mut operation = adapter
            .clone().start_fence(
                request.clone(),
                TerminalStatus::Failed,
                "business abort".into(),
            );
        adapter
            .publish_terminal_status(&request, TerminalStatus::Cancelled)
            .unwrap();
        // The execution state can be promoted while an earlier publisher is
        // descheduled, before it reaches the transport registry.
        adapter.publish_terminal_status(&request, TerminalStatus::Failed).unwrap();
        crate::support::task::block_on(adapter.clone().start_begin_closing(request.clone(), TerminalStatus::Succeeded)).unwrap();


        let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        assert!(operation.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            *boundary.calls.lock().unwrap(),
            ["a_stage.interface.produce", "z_sink.interface.consume"]
        );
        assert_eq!(
            adapter.network.outbound_count(Some(&request)),
            2,
            "both peers retain their first physical ACK before the Stage wake is polled"
        );
        // Sink has now woken Stage. Observe that real completion while keeping
        // the independently blocked Sink acknowledgment physically owned.
        assert!(operation.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            adapter.network.outbound_count(Some(&request)),
            1,
            "a delayed fence must still retain its remote physical ACK"
        );
        assert_eq!(
            adapter.network.handlers.diagnostic_terminal_hints(),
            json!([[request, "CANCELLED"]])
        );
        release.resolve(Ok(json!({})));
        assert!(matches!(
            operation.as_mut().poll(&mut cx),
            Poll::Ready(Ok(()))
        ));
        assert_eq!(adapter.network.outbound_count(Some(&request)), 0);
        assert!(
            adapter
                .network
                .handlers
                .mark_terminal_status(&request, TerminalStatus::Failed)
                .is_err(),
            "explicit conflicting status publication must remain rejected"
        );
    }
}

#[cfg(test)]
mod native_engine_concurrency_tests {
    use super::*;
    use crate::{
        execution::{invocation::ForwardInvocation, EngineOptions, ForwardRegistry},
        graph::{
            compiler::compile_graph,
            model::{Dependency, Node, StructuredGraph},
        },
        runtime::models::ActivationPayload,
        support::promise::{promise, Promise, Resolver},
        transport::{Endpoint},
    };
    use serde_json::json;
    use std::{
        future::Future,
        sync::atomic::{AtomicBool, Ordering},
        task::{Context, Poll, Wake, Waker},
        time::{Duration, Instant},
    };
    #[derive(Default)]
    struct BarrierState {
        entered: usize,
        opened: bool,
        waiters: Vec<Resolver<()>>,
    }
    struct Barrier {
        state: Mutex<BarrierState>,
        forced: AtomicBool,
    }
    impl Barrier {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                state: Default::default(),
                forced: AtomicBool::new(false),
            })
        }
        fn enter(&self) -> Promise<()> {
            let (ready, done) = promise();
            let waiters = {
                let mut state = self.state.lock().unwrap();
                state.entered += 1;
                if state.opened {
                    vec![ready]
                } else {
                    state.waiters.push(ready);
                    if state.entered == 16 {
                        state.opened = true;
                        std::mem::take(&mut state.waiters)
                    } else {
                        vec![]
                    }
                }
            };
            for ready in waiters {
                ready.resolve(());
            }
            done
        }
        fn release_if_stuck(&self) {
            let waiters = {
                let mut state = self.state.lock().unwrap();
                if state.opened {
                    return;
                }
                self.forced.store(true, Ordering::Release);
                state.opened = true;
                std::mem::take(&mut state.waiters)
            };
            for ready in waiters {
                ready.resolve(());
            }
        }
    }
    struct ThreadWake(std::thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    fn wait<F: Future>(future: F) -> F::Output {
        let deadline = Instant::now() + Duration::from_secs(10);
        let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        loop {
            match future.as_mut().poll(&mut cx) {
                Poll::Ready(value) => return value,
                Poll::Pending => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    assert!(
                        !remaining.is_zero(),
                        "native engine physical drain timed out"
                    );
                    std::thread::park_timeout(remaining);
                }
            }
        }
    }
    #[test]
    fn selected_destination_dp_reaches_forward_invocation() {
        let mut graph = StructuredGraph::default();
        let mut source = Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]);
        source.wait_outputs_or = vec![vec![Dependency::new("worker.interface.inspect", "dp", "dp")]];
        graph.add_graph_call(source);
        let mut worker = Node::interface("worker", "inspect",
            vec![vec![Dependency::new("entry.graph_call.run", "input", "input")]]);
        worker.load_balance = Some(crate::graph::model::StrategyInfo {
            name: "SessionLoadBalance".into(), details: Default::default(),
        });
        graph.add_interface(worker);
        let plan = Arc::new(compile_graph(&graph).unwrap());
        let local = Endpoint { role: "entry".into(), instance_id: "dp-owner".into(),
            boot_id: "boot".into(), ip: "127.0.0.1".into(), port: 0.into(),
            ipc_path: String::new(), dp_idx: None };
        let destination = local.clone();
        let network = Arc::new(NativeTransport::new(local,
            Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
            Arc::new(move |_, node| {
                let mut selected = destination.clone();
                if node == "worker.interface.inspect" { selected.dp_idx = Some(1.into()); }
                Ok(selected)
            }), Duration::from_secs(10)).unwrap());
        let adapter = EngineTransport::new(network.clone(), "default".into(), &plan, "");
        let forwards = ForwardRegistry::new();
        forwards.register("worker.interface.inspect", Arc::new(
            |_: ActivationPayload, invocation: &ForwardInvocation,
             emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                emit(json!({"dp": invocation.user_meta.get("dp_room")}).as_object().unwrap().clone())
            })).unwrap();
        let engine = ControlFlowEngine::new(plan, forwards, EngineOptions::default(), Some(adapter.clone())).unwrap();
        adapter.attach(&engine);
        let handle = engine.start_graph_call(RequestKey::new("dp-selected", "run").unwrap(),
            "run", json!({"input": 3}).as_object().unwrap().clone(),
            json!({"dp_room": 0}).as_object().unwrap().clone()).unwrap();
        let output = wait(handle.drain()).unwrap();
        let selected = output[0].data["dp"].clone();
        wait(engine.close()).unwrap();
        assert_eq!(engine.snapshot()["contexts"], json!(0));
        assert_eq!(network.outbound_count(None), 0);
        assert_eq!(selected, json!(1), "selected endpoint must override request-default DP");
    }

    #[test]
    fn native_engine_data_and_result_ack_barriers_do_not_hold_four_workers() {
        let mut graph = StructuredGraph::default();
        let mut source =
            Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]);
        source.wait_outputs_or = vec![vec![Dependency::new(
            "worker.interface.double",
            "answer",
            "answer",
        )]];
        graph.add_graph_call(source);
        graph.add_interface(Node::interface(
            "worker",
            "double",
            vec![vec![Dependency::new(
                "entry.graph_call.run",
                "input",
                "input",
            )]],
        ));
        let plan = Arc::new(compile_graph(&graph).unwrap());
        let local = Endpoint {
            role: "entry".into(),
            instance_id: "owner".into(),
            boot_id: "owner-boot".into(),
            ip: "127.0.0.1".into(),
            port: 0.into(),
            ipc_path: String::new(),
            dp_idx: None,
        };
        let network = Arc::new(
            NativeTransport::new(
                local.clone(),
                Arc::new(
                    HandlerRegistry::new(Duration::from_secs(60)).unwrap(),
                ),
                Arc::new(move |_, _| Ok(local.clone())),
                Duration::from_secs(10),
            )
            .unwrap(),
        );
        let adapter = EngineTransport::new(network.clone(), "default".into(), &plan, "");
        let data = Barrier::new();
        let results = Barrier::new();
        let (data_gate, result_gate) = (data.clone(), results.clone());
        adapter.set_registration_hook(Arc::new(move|registry,request,node,mut handlers,generation| {
   let family=if node=="worker.interface.double" {Some((MessageFamily::Data,data_gate.clone()))}else if node=="__result_owner__" {Some((MessageFamily::Result,result_gate.clone()))}else{None};
   if let Some((family,gate))=family {
    let original=handlers.handlers.remove(&family);
    let original_async=handlers.async_handlers.remove(&family);
    assert!(original.is_some() || original_async.is_some());
    handlers.async_handlers.insert(family,Arc::new(move|event,work|{let original=original.clone();let original_async=original_async.clone();let gate=gate.clone();Box::pin(async move {
     if matches!(&event,Event::DataEvent(_)|Event::DataEventBatch(_))||matches!(&event,Event::ResultEnvelope(result) if result.kind==crate::protocol::ResultKind::Wait) {
      gate.enter().await.ok_or_else(||Error::Runtime("native ACK barrier owner disappeared".into()))?;
     }
     if let Some(original)=original_async {original(event,work).await}
     else {original.unwrap()(&event,work.as_deref())}
    })}));
   }
   registry.register(request,node,handlers,generation)
  }));
        let forwards = ForwardRegistry::new();
        forwards
            .register(
                "worker.interface.double",
                Arc::new(
                    |input: ActivationPayload,
                     _: &ForwardInvocation,
                     emit: &mut (dyn FnMut(Fields) -> Result<()> + Send)| {
                        emit(
                            json!({"answer":input.flat()["input"].as_i64().unwrap()*2})
                                .as_object()
                                .unwrap()
                                .clone(),
                        )
                    },
                ),
            )
            .unwrap();
        let engine = ControlFlowEngine::new(
            plan,
            forwards,
            EngineOptions {
                worker_count: 4,
                ..Default::default()
            },
            Some(adapter.clone()),
        )
        .unwrap();
        adapter.attach(&engine);
        // A failed assertion must release retained physical callbacks instead of
        // leaving a blocked worker during test process shutdown.
        let (data_timeout, result_timeout) = (data.clone(), results.clone());
        let _rescue = crate::support::deadline::schedule(Duration::from_secs(5), move || {
            data_timeout.release_if_stuck();
            result_timeout.release_if_stuck();
        })
        .unwrap();
        let handles: Vec<_> = (0..16)
            .map(|index| {
                engine
                    .start_graph_call(
                        RequestKey::new(format!("native-barrier-{index}"), "run").unwrap(),
                        "run",
                        json!({"input":index}).as_object().unwrap().clone(),
                        Fields::new(),
                    )
                    .unwrap()
            })
            .collect();
        for (index, handle) in handles.into_iter().enumerate() {
            let output = wait(handle.drain()).unwrap();
            assert_eq!(output[0].data["answer"], json!(index * 2));
            assert!(output
                .iter()
                .all(|result| result.kind != crate::protocol::ResultKind::Error));
        }
        assert_eq!(data.state.lock().unwrap().entered, 16);
        assert_eq!(results.state.lock().unwrap().entered, 16);
        assert!(
            !data.forced.load(Ordering::Acquire),
            "DATA ACK waits held native engine workers"
        );
        assert!(
            !results.forced.load(Ordering::Acquire),
            "result ACK waits held native engine workers"
        );
        wait(engine.close()).unwrap();
        assert_eq!(engine.snapshot()["contexts"], json!(0));
        assert_eq!(network.outbound_count(None), 0);
    }
}
