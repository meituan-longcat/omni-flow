//! Native execution over a shared in-memory ingress/fault owner.
use super::{
    memory::{AsyncDelivery, MemoryTransport},
    registry::{HandlerRegistry, HandlerSet},
    MessageFamily,
};
use crate::execution::{
    engine::WeakControlFlowEngine, ControlFlowEngine, ExecutionTransport, GraphCallContext,
};
use crate::graph::CompiledGraph;
use crate::protocol::{Event, RequestKey, ResultEnvelope, TerminalStatus, WorkBatch};
use crate::runtime::models::Fields;
use crate::{Error, Result};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, Weak},
};

#[derive(Default)]
pub struct MemoryExecutionHub {
    engines: Mutex<HashMap<(String, Option<String>), WeakControlFlowEngine>>,
    adapters: Mutex<HashMap<(String, Option<String>), Weak<MemoryEngineTransport>>>,
    origins: Mutex<HashMap<RequestKey, Weak<GraphCallContext>>>,
}
pub struct MemorySdkPayload {
    pub value: Value,
    pub event: Option<Event>,
}
pub type MemorySdkAsyncHook = Arc<
    dyn Fn(
            String,
            MemorySdkPayload,
            Option<crate::execution::invocation::CancellationToken>,
        ) -> super::registry::RegistryFuture<'static, bool>
        + Send
        + Sync,
>;
pub type MemorySdkHook = Arc<dyn Fn(&str, MemorySdkPayload) -> Result<bool> + Send + Sync>;
pub type MemorySdkSelection = Arc<dyn Fn(&str) -> Result<bool> + Send + Sync>;
/// One request's registration binding. Execution classification and execution
/// consume the same immutable hooks, even if startup setters run concurrently.
struct MemoryRegistration {
    handler: Option<super::engine_adapter::RegistrationHook>,
    bind: Option<(MemorySdkHook, Option<MemorySdkSelection>)>,
}
impl MemoryRegistration {
    fn is_native(&self) -> bool { self.handler.is_none() && self.bind.is_none() }
    fn bind(&self, context: &Arc<GraphCallContext>, graph_id: &str) -> Result<bool> {
        let Some((callback, selection)) = &self.bind else { return Ok(false); };
        if let Some(select) = selection {
            if !select("bind_graph")? { return Ok(false); }
        }
        callback("bind_graph", MemorySdkPayload {
            value: json!({"request":context.request,"graph_id":graph_id}), event: None,
        })
    }
}
pub struct MemoryEngineTransport {
    core: Arc<MemoryTransport>,
    hub: Arc<MemoryExecutionHub>,
    graph: String,
    role: Option<String>,
    nodes: Vec<String>,
    engine: Mutex<Option<WeakControlFlowEngine>>,
    hooks: Mutex<Option<(HashSet<String>, MemorySdkHook)>>,
    async_hooks: Mutex<Option<(HashSet<String>, MemorySdkAsyncHook)>>,
    hook_selection: Mutex<Option<MemorySdkSelection>>,
    registration_hook: Mutex<Option<super::engine_adapter::RegistrationHook>>,
}
impl MemoryExecutionHub {
    fn engine(&self, graph: &str, node: &str) -> Result<ControlFlowEngine> {
        let role = node.split('.').next().unwrap_or_default().to_owned();
        let engines = self.engines.lock().unwrap();
        engines
            .get(&(graph.to_owned(), Some(role)))
            .or_else(|| engines.get(&(graph.to_owned(), None)))
            .and_then(WeakControlFlowEngine::upgrade)
            .ok_or_else(|| Error::Runtime(format!("no in-memory engine owns {graph:?}/{node:?}")))
    }
    fn origin(&self, request: &RequestKey) -> Result<Arc<GraphCallContext>> {
        self.origins
            .lock()
            .unwrap()
            .get(request)
            .and_then(Weak::upgrade)
            .ok_or_else(|| Error::Runtime("in-memory result origin no longer exists".into()))
    }
    fn participants(
        &self,
        request: &RequestKey,
    ) -> Vec<(ControlFlowEngine, Arc<GraphCallContext>)> {
        let engines = self
            .engines
            .lock()
            .unwrap()
            .values()
            .filter_map(WeakControlFlowEngine::upgrade)
            .collect::<Vec<_>>();
        engines
            .into_iter()
            .filter_map(|engine| {
                engine
                    .context_for_request(request)
                    .map(|context| (engine, context))
            })
            .collect()
    }
    fn register(
        registry: &HandlerRegistry,
        engine: &ControlFlowEngine,
        context: &Arc<GraphCallContext>,
        nodes: &[String],
        generation: Option<u64>,
        hook: Option<&super::engine_adapter::RegistrationHook>,
    ) -> Result<()> {
        for node in nodes {
            if !context.coordinators.contains_key(node) {
                continue;
            }
            let mut handlers = HandlerSet {
                owner_identity: Arc::as_ptr(context) as u64,
                ..Default::default()
            };
            for family in [
                MessageFamily::Data,
                MessageFamily::Settlement,
                MessageFamily::Lease,
            ] {
                let engine = engine.downgrade();
                let target = node.clone();
                // Input preparation may await native MM work on the same runtime.
                // Keep ingress suspended instead of blocking a Future worker.
                handlers.async_handlers.insert(
                    family,
                    Arc::new(move |event, work| {
                        let engine = engine.clone();
                        let target = target.clone();
                        Box::pin(async move {
                            let engine = engine
                                .upgrade()
                                .ok_or_else(|| Error::Runtime("in-memory engine stopped".into()))?;
                            engine.receive_owned_async(event, &target, work.as_deref()).await?;
                            Ok(Value::Null)
                        })
                    }),
                );
            }
            match hook {
                Some(hook) => hook(registry, &context.request, node, handlers, generation)?,
                None => registry.register(&context.request, node, handlers, generation)?,
            };
        }
        Ok(())
    }
}
impl MemoryEngineTransport {
    fn register_remote_with_hooks(&self, context: &Arc<GraphCallContext>, graph_id: &str, hooks: &MemoryRegistration) -> Result<()> {
        if graph_id != self.graph {
            return Err(Error::Protocol("in-memory graph binding mismatch".into()));
        }
        if !hooks.bind(context, graph_id)? {
            self.core
                .handlers
                .bind_graph(&context.request, graph_id, None)?;
        }
        MemoryExecutionHub::register(&self.core.handlers, &self.engine()?, context, &self.nodes, None, hooks.handler.as_ref())
    }
    fn register_origin_with_hooks(&self, context: &Arc<GraphCallContext>, graph_id: &str, hooks: &MemoryRegistration) -> Result<()> {
        if graph_id != self.graph {
            return Err(Error::Protocol("in-memory graph binding mismatch".into()));
        }
        self.hub
            .origins
            .lock()
            .unwrap()
            .insert(context.request.clone(), Arc::downgrade(context));
        if !hooks.bind(context, graph_id)? {
            self.core
                .handlers
                .bind_graph(&context.request, graph_id, None)?;
        }
        MemoryExecutionHub::register(&self.core.handlers, &self.engine()?, context, &self.nodes, None, hooks.handler.as_ref())?;
        let mut result = HandlerSet {
            owner_identity: Arc::as_ptr(context) as u64,
            ..Default::default()
        };
        let origin = Arc::downgrade(context);
        let engine = self.engine()?.downgrade();
        result.handlers.insert(
            MessageFamily::Result,
            Arc::new(move |event, _| {
                if let Event::ResultEnvelope(result) = event {
                    engine
                        .upgrade()
                        .ok_or_else(|| Error::Runtime("result origin stopped".into()))?
                        .receive_result(result.clone())?;
                    Ok(Value::Null)
                } else {
                    Err(Error::Protocol("expected in-memory result".into()))
                }
            }),
        );
        self.register_one_with_hook(&context.request, "__result_owner__", result, None, hooks.handler.as_ref())?;
        let mut work = HandlerSet {
            owner_identity: Arc::as_ptr(context) as u64,
            ..Default::default()
        };
        let engine = self.engine()?.downgrade();
        let async_engine = engine.clone();
        let async_origin = origin.clone();
        work.async_handlers.insert(
            MessageFamily::Work,
            Arc::new(move |event, _| {
                let engine = async_engine.clone();
                let origin = async_origin.clone();
                Box::pin(async move {
                    let _origin = origin
                        .upgrade()
                        .ok_or_else(|| Error::Runtime("work origin stopped".into()))?;
                    if let Event::WorkBatch(batch) = event {
                        engine
                            .upgrade()
                            .ok_or_else(|| Error::Runtime("work origin engine stopped".into()))?
                            .receive_work_async(batch)
                            .await?;
                        Ok(Value::Null)
                    } else {
                        Err(Error::Protocol("expected in-memory work".into()))
                    }
                })
            }),
        );
        work.handlers.insert(
            MessageFamily::Work,
            Arc::new(move |event, _| {
                let _origin = origin
                    .upgrade()
                    .ok_or_else(|| Error::Runtime("work origin stopped".into()))?;
                if let Event::WorkBatch(batch) = event {
                    engine
                        .upgrade()
                        .ok_or_else(|| Error::Runtime("work origin engine stopped".into()))?
                        .receive_work(batch.clone())?;
                    Ok(Value::Null)
                } else {
                    Err(Error::Protocol("expected in-memory work".into()))
                }
            }),
        );
        self.register_one_with_hook(&context.request, "__work_owner__", work, None, hooks.handler.as_ref())
    }
    fn registration_snapshot(&self) -> MemoryRegistration {
        let handler = self.registration_hook.lock().unwrap().clone();
        let bind = self.hooks.lock().unwrap().as_ref()
            .filter(|(names, _)| names.contains("bind_graph"))
            .map(|(_, callback)| callback.clone());
        MemoryRegistration {
            handler,
            bind: bind.map(|callback| (callback, self.hook_selection.lock().unwrap().clone())),
        }
    }
    pub fn new(
        core: Arc<MemoryTransport>,
        graph: String,
        plan: &CompiledGraph,
        role: Option<String>,
    ) -> Arc<Self> {
        let hub = {
            let mut shared = core.execution.lock().unwrap();
            shared
                .get_or_insert_with(|| Arc::new(MemoryExecutionHub::default()))
                .clone()
        };
        let nodes = plan
            .nodes()
            .into_iter()
            .filter(|node| {
                role.as_ref()
                    .map_or(true, |role| node.split('.').next() == Some(role.as_str()))
            })
            .collect();
        Arc::new(Self {
            core,
            hub,
            graph,
            role,
            nodes,
            engine: Mutex::new(None),
            hooks: Mutex::new(None),
            async_hooks: Mutex::new(None),
            hook_selection: Mutex::new(None),
            registration_hook: Mutex::new(None),
        })
    }
    pub(crate) fn set_registration_hook(&self, hook: super::engine_adapter::RegistrationHook) {
        let previous = self.registration_hook.lock().unwrap().replace(hook);
        drop(previous);
    }
    fn register_nodes(
        &self,
        registry: &HandlerRegistry,
        context: &Arc<GraphCallContext>,
        nodes: &[String],
        generation: Option<u64>,
    ) -> Result<()> {
        let hook = self.registration_hook.lock().unwrap().clone();
        MemoryExecutionHub::register(
            registry,
            &self.engine()?,
            context,
            nodes,
            generation,
            hook.as_ref(),
        )
    }
    fn register_one_with_hook(
        &self, request: &RequestKey, node: &str, handlers: HandlerSet,
        generation: Option<u64>, hook: Option<&super::engine_adapter::RegistrationHook>,
    ) -> Result<()> {
        match hook {
            Some(hook) => hook(&self.core.handlers, request, node, handlers, generation),
            None => self
                .core
                .handlers
                .register(request, node, handlers, generation),
        }
    }
    pub fn set_sdk_hooks(&self, names: HashSet<String>, callback: MemorySdkHook) {
        let previous = self.hooks.lock().unwrap().replace((names, callback));
        drop(previous);
    }
    pub fn set_sdk_async_hooks(&self, names: HashSet<String>, callback: MemorySdkAsyncHook) {
        let previous = self.async_hooks.lock().unwrap().replace((names, callback));
        drop(previous);
    }
    pub fn set_sdk_hook_selection(&self, selection: MemorySdkSelection) {
        let previous = self.hook_selection.lock().unwrap().replace(selection);
        drop(previous);
    }
    fn sdk_hook_async(&self, name: &'static str, payload: Value) -> super::registry::RegistryFuture<'static, bool> {
        let callback = self.async_hooks.lock().unwrap().as_ref()
            .filter(|(names, _)| names.contains(name)).map(|(_, callback)| callback.clone());
        let selection = self.hook_selection.lock().unwrap().clone();
        Box::pin(async move {
            let Some(callback) = callback else { return Ok(false); };
            if let Some(select) = selection { if !select(name)? { return Ok(false); } }
            callback(name.into(), MemorySdkPayload {value: payload, event: None}, None).await
        })
    }
    pub fn attach(self: &Arc<Self>, engine: &ControlFlowEngine) {
        *self.engine.lock().unwrap() = Some(engine.downgrade());
        self.hub
            .engines
            .lock()
            .unwrap()
            .insert((self.graph.clone(), self.role.clone()), engine.downgrade());
        self.hub.adapters.lock().unwrap().insert(
            (self.graph.clone(), self.role.clone()),
            Arc::downgrade(self),
        );
        let hub = Arc::downgrade(&self.hub);
        self.core.handlers.set_default_bootstrap_async(Arc::new(
            move |registry, request, node, graph, generation| {
                let hub=hub.clone();
                Box::pin(async move {
                let hub = hub
                    .upgrade()
                    .ok_or_else(|| Error::Runtime("in-memory execution owner stopped".into()))?;
                let engine = hub.engine(&graph, &node)?;
                let context = if let Some(context) = engine.context_for_request(&request) {
                    context
                } else {
                    let origin = hub.origin(&request)?;
                    engine.attach_remote_graph_call_prepared_async(
                        request.clone(),
                        &origin.graph_call,
                        Fields::new(), None, true,
                    ).await?
                };
                let nodes = context.coordinators.keys().cloned().collect::<Vec<_>>();
                let role = node.split('.').next().unwrap_or_default().to_owned();
                let adapter = {
                    let adapters = hub.adapters.lock().unwrap();
                    adapters
                        .get(&(graph.clone(), Some(role)))
                        .or_else(|| adapters.get(&(graph.clone(), None)))
                        .and_then(Weak::upgrade)
                }
                .ok_or_else(|| Error::Runtime("in-memory registration owner stopped".into()))?;
                adapter.register_nodes(registry, &context, &nodes, Some(generation))
                })
            },
        ));
    }
    fn engine(&self) -> Result<ControlFlowEngine> {
        self.engine
            .lock()
            .unwrap()
            .as_ref()
            .and_then(WeakControlFlowEngine::upgrade)
            .ok_or_else(|| Error::Runtime("in-memory execution engine stopped".into()))
    }

    fn send_async(
        &self,
        event: Event,
        target: String,
        work: Option<String>,
    ) -> crate::execution::registry::ForwardFuture {
        let method = match &event {
            Event::DataEvent(_) | Event::DataEventBatch(_) => "send_data",
            Event::DeliverySettlement(_)
            | Event::ActivationTerminalSettlement(_)
            | Event::ActivationSettlement(_) => "send_settlement",
            Event::LeaseSeal(_) | Event::LeaseSealBatch(_) => "send_lease",
            Event::ResultEnvelope(_) => "send_result",
            Event::WorkBatch(_) => "send_work",
        };
        let asynchronous = self
            .async_hooks
            .lock()
            .unwrap()
            .as_ref()
            .filter(|(names, _)| names.contains(method))
            .map(|(_, callback)| callback.clone());
        let synchronous = self
            .hooks
            .lock()
            .unwrap()
            .as_ref()
            .filter(|(names, _)| names.contains(method))
            .map(|(_, callback)| callback.clone());
        let core = self.core.clone();
        let graph = self.graph.clone();
        let selection = self.hook_selection.lock().unwrap().clone();
        // Terminal/control publication must survive request cancellation.
        // Business sends can stop, but their SDK physical completion is joined.
        let interruptible = matches!(&event, Event::DataEvent(_) | Event::DataEventBatch(_))
            || matches!(&event,Event::ResultEnvelope(value) if matches!(value.kind,crate::protocol::ResultKind::Wait|crate::protocol::ResultKind::BusinessFinish));
        let cancellation = interruptible
            .then(|| {
                self.engine()
                    .ok()
                    .and_then(|engine| engine.context_for_request(event.request()))
                    .map(|context| context.cancellation_token())
            })
            .flatten();
        Box::pin(async move {
            let selected = (asynchronous.is_some() || synchronous.is_some())
                && selection.map_or(Ok(true), |select| select(method))?;
            let payload = selected.then(|| MemorySdkPayload {
                value: json!({"target_node":target,"work_id":work,"graph_id":graph}),
                event: Some(event.clone()),
            });
            if let Some(callback) = asynchronous.filter(|_| selected) {
                if callback(method.into(), payload.unwrap(), cancellation).await? {
                    return Ok(());
                }
            } else if let Some(callback) = synchronous.filter(|_| selected) {
                // Native custom hooks may block. Keep them off the shared
                // Future workers even when an engine elects async delivery.
                static HOOKS: std::sync::OnceLock<Result<crate::support::worker::WorkerPool>> =
                    std::sync::OnceLock::new();
                let pool = HOOKS
                    .get_or_init(|| crate::support::worker::WorkerPool::new(4, "memory-hook"))
                    .as_ref()
                    .map_err(Clone::clone)?;
                let (ready, done) = crate::support::promise::promise();
                pool.submit(Box::new(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        callback(method, payload.unwrap())
                    }))
                    .unwrap_or_else(|_| Err(Error::Runtime("memory SDK hook panicked".into())));
                    ready.resolve(result);
                }))?;
                if done
                    .await
                    .ok_or_else(|| Error::Runtime("memory SDK hook owner stopped".into()))??
                {
                    return Ok(());
                }
            }
            let registry = core.handlers.clone();
            let physical = event.clone();
            let delivery: AsyncDelivery = Arc::new(move |_, observer| {
                let registry = registry.clone();
                let physical = physical.clone();
                let target = target.clone();
                let graph = graph.clone();
                let work = work.clone();
                Box::pin(async move {
                    registry
                        .dispatch_observed_async(
                            &physical,
                            &target,
                            &graph,
                            work.as_deref(),
                            None,
                            0,
                            Some(observer),
                        )
                        .await
                })
            });
            core.send_async(event, delivery)?.await
        })
    }
}
impl ExecutionTransport for MemoryEngineTransport {
    fn start_delivery(
        self: Arc<Self>,
        event: Event,
        target: String,
        work_id: Option<String>,
        _context: Arc<GraphCallContext>,
    ) -> crate::execution::registry::ForwardFuture {
        self.send_async(event, target, work_id)
    }

    fn begin_remote_retirement(
        &self,
        request: &RequestKey,
    ) -> Result<Option<super::lifecycle::RetirementLease>> {
        self.core.handlers.begin_retiring(request).map(Some)
    }
    fn abort_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&super::lifecycle::RetirementLease>,
    ) {
        if let Some(lease) = lease {
            self.core.handlers.cancel_retiring(request, lease);
        }
    }
    fn finish_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&super::lifecycle::RetirementLease>,
    ) -> Result<()> {
        let lease = lease
            .ok_or_else(|| Error::Runtime("shared participant retirement has no lease".into()))?;
        if !self
            .core
            .handlers
            .retire_participant_cas(request, lease, &self.nodes)
        {
            return Err(Error::Runtime(
                "shared participant retirement generation changed".into(),
            ));
        }
        Ok(())
    }
    fn context_registration(self: Arc<Self>, graph_id: String) -> crate::execution::engine::ContextInitialization {
        use crate::execution::engine::{ContextInitialization, ContextInitializer};
        let hooks = self.registration_snapshot();
        let native = hooks.is_native();
        let operation: ContextInitializer = Arc::new(move |context| {
            if context.remote { self.register_remote_with_hooks(context, &graph_id, &hooks) }
            else { self.register_origin_with_hooks(context, &graph_id, &hooks) }
        });
        if native { ContextInitialization::Native(operation) }
        else { ContextInitialization::Worker(operation) }
    }
    fn register_remote(&self, context: &Arc<GraphCallContext>, graph_id: &str) -> Result<()> {
        self.register_remote_with_hooks(context, graph_id, &self.registration_snapshot())
    }
    fn register_origin(&self, context: &Arc<GraphCallContext>, graph_id: &str) -> Result<()> {
        self.register_origin_with_hooks(context, graph_id, &self.registration_snapshot())
    }
    fn start_destination(self: Arc<Self>, request: RequestKey, target: String) -> super::network::TransportFuture<'static, String> {
        let _ = request;
        let destination = Ok(target.split('.').next().unwrap_or(&target).to_owned());
        Box::pin(async move { destination })
    }




    fn start_publish_result(
        self: Arc<Self>,
        event: ResultEnvelope,
    ) -> crate::execution::registry::ForwardFuture {
        self.send_async(
            Event::ResultEnvelope(event),
            "__result_owner__".into(),
            None,
        )
    }
    fn start_publish_work(self: Arc<Self>, event: WorkBatch) -> crate::execution::registry::ForwardFuture {
        self.send_async(Event::WorkBatch(event), "__work_owner__".into(), None)
    }

    fn start_flush(self: Arc<Self>, request: RequestKey) -> crate::execution::registry::ForwardFuture {
        let hook = self.sdk_hook_async("flush", json!({"request":request}));
        let core = self.core.clone();
        Box::pin(async move {
            hook.await?;
            core.flush(Some(&request)).await;
            core.handlers.wait_ingress(&request).await;
            Ok(())
        })
    }
    fn start_flush_remote_retirement(self: Arc<Self>, request: RequestKey) -> crate::execution::registry::ForwardFuture {
        let hook = self.sdk_hook_async("flush", json!({"request":request}));
        let core = self.core.clone();
        Box::pin(async move {
            hook.await?;
            core.flush_retirement(&request).await;
            core.handlers.wait_ingress(&request).await;
            Ok(())
        })
    }


    fn start_fence(self: Arc<Self>, request: RequestKey, status: TerminalStatus, reason: String) -> crate::execution::registry::ForwardFuture {
        let participants = self.hub.participants(&request);
        Box::pin(async move {
            for (_, context) in participants {
                if context.remote {
                    match status {
                        TerminalStatus::Failed => context.fail_error_async(Error::Runtime(reason.clone())).await,
                        TerminalStatus::Cancelled => context.cancel(&reason),
                        TerminalStatus::Succeeded => {},
                    }
                }
            }
            Ok(())
        })
    }

    fn publish_terminal_status(&self, request: &RequestKey, status: TerminalStatus) -> Result<()> {
        self.core.handlers.mark_participant_status(request, status)
    }
    fn start_begin_closing(self: Arc<Self>, request: RequestKey, status: TerminalStatus) -> crate::execution::registry::ForwardFuture {
        let hook = self.sdk_hook_async("begin_closing", json!({"request":request,"terminal_status":status}));
        let core = self.core.clone();
        Box::pin(async move {
            core.handlers.mark_participant_status(&request, status)?;
            if !hook.await? { core.handlers.begin_closing(&request)?; }
            Ok(())
        })
    }

    fn start_mark_terminal(self: Arc<Self>, request: RequestKey, status: TerminalStatus) -> crate::execution::registry::ForwardFuture {
        let hook = self.sdk_hook_async("mark_terminal", json!({"request":request,"terminal_status":status}));
        let core = self.core.clone();
        Box::pin(async move {

            if !hook.await? { core.handlers.mark_terminal(&request, Some(status))?; }
            Ok(())
        })
    }

    fn discard_request_handlers(&self, request: &RequestKey) -> Result<()> {
        self.core.handlers.discard_business_handlers(request);
        Ok(())
    }
    fn cleanup_request(&self, request: &RequestKey) -> Result<()> {
        let origin = self.hub.origins.lock().unwrap().remove(request);
        drop(origin);
        self.core.handlers.cleanup_request(request)
    }
    fn abort_registration(&self, context: &Arc<GraphCallContext>) -> Result<()> {
        self.core.handlers.abort_context_registration(
            &context.request,
            &self.graph,
            Arc::as_ptr(context) as u64,
        );
        let removed = {
            let mut origins = self.hub.origins.lock().unwrap();
            if origins
                .get(&context.request)
                .and_then(Weak::upgrade)
                .is_some_and(|origin| Arc::ptr_eq(&origin, context))
            {
                origins.remove(&context.request)
            } else {
                None
            }
        };
        drop(removed);
        Ok(())
    }
}

#[cfg(test)]
mod fence_tests {
    use super::*;
    use crate::transport::{memory::FaultPlan};
    use std::time::Duration;

    #[test]
    fn delayed_failed_fence_keeps_cancelled_origin_status() {
        let request = RequestKey::new("session", "delayed-fence").unwrap();
        let handlers = Arc::new(
            HandlerRegistry::new(Duration::from_secs(60)).unwrap(),
        );
        handlers.bind_graph(&request, "graph", None).unwrap();
        let core = MemoryTransport::new(handlers.clone(), FaultPlan::default(), false, 16).unwrap();
        let adapter = Arc::new(MemoryEngineTransport {
            core,
            hub: Arc::new(MemoryExecutionHub::default()),
            graph: "graph".into(),
            role: None,
            nodes: vec![],
            engine: Default::default(),
            hooks: Default::default(),
            async_hooks: Default::default(),
            hook_selection: Default::default(),
            registration_hook: Default::default(),
        });
        adapter
            .publish_terminal_status(&request, TerminalStatus::Failed)
            .unwrap();
        adapter
            .publish_terminal_status(&request, TerminalStatus::Cancelled)
            .unwrap();
        // The execution state can be promoted while an earlier publisher is
        // descheduled, before it reaches the transport registry.
        adapter.publish_terminal_status(&request, TerminalStatus::Failed).unwrap();
        crate::support::task::block_on(adapter.clone().start_begin_closing(request.clone(), TerminalStatus::Succeeded)).unwrap();


        // The failed fence was queued before cancellation promoted the origin.
        // Dispatching that actual transport job must not rewind its local hint.
        crate::support::task::block_on(adapter.clone().start_fence(request.clone(), TerminalStatus::Failed, "business abort".into())).unwrap();
        assert_eq!(
            handlers.diagnostic_terminal_hints(),
            json!([[request, "CANCELLED"]]),
        );
        assert!(
            handlers
                .mark_terminal_status(&request, TerminalStatus::Failed)
                .is_err(),
            "explicit conflicting status publication must remain rejected"
        );
    }
}
