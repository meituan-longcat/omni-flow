//! Explicit, statically linked user implementations. Resolution is a startup
//! operation; execution holds typed Rust owners, never a Python callable.
//!
//! Register factories from the embedding binary/module before constructing
//! roles. This registry is local to that linked runtime: it is NOT an ABI for
//! exchanging trait objects with independently compiled dynamic libraries.
pub mod native_forward;
pub mod compute_release;

use crate::execution::{Forward, invocation::{CancellationToken, ForwardInvocation}, registry::{AsyncEmit, ForwardFuture}};
use crate::roles::{cancellation::{InterfaceCancelContext, HookKey, HookOutcome, HookResult}, hooks::{ActiveCancelInterfaces, CancelHookFlights, CancelInterfaceMember}, graph_call::OriginFuture};
use crate::runtime::models::{ActivationPayload, Fields};
use crate::transport::http::Handler;
pub use omni_native_runtime::service_abi::ExecutionContract;
use crate::{Error, Result};
use serde_json::Value;
use std::{collections::HashMap, sync::{Arc, OnceLock, RwLock}, time::Duration};

pub trait Cancel: Send + Sync + 'static {
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::UNVERIFIED}
    /// Cleanup joins the forward's physical completion (including output ACK).
    /// Signal forward cancellation first while retaining the callback resource
    /// fence. Business hooks needing the live forward keep the default order.
    fn cancel_forward_before_cleanup(&self)->bool {false}
    /// On cancellation, finish actual IO/cleanup before resolving. Dropping an
    /// observer is never evidence that the body has physically stopped.
    fn cancel(&self, context: InterfaceCancelContext, cancellation: CancellationToken) -> OriginFuture<()>;
}
pub trait Transform: Send + Sync + 'static {
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::UNVERIFIED}
    fn transform(&self, value: Value) -> Result<Value>;
}
/// Bounded, local Entry policy hooks. Implementations own business state only;
/// graph startup, cancellation and physical completion stay with the origin.
/// This is a statically linked interface, not a cross-cdylib ABI.
pub trait EntryPolicy: Send + Sync + 'static {
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::UNVERIFIED}
    fn prepare(&self, graph: &str, session: &str, inputs: serde_json::Map<String, Value>)
        -> Result<serde_json::Map<String, Value>>;
    fn output(&self, session: &str, generation: &str, value: Value) -> Result<Value>;
}
/// Static implementation evidence travels with the handler, including every
/// graph/service captured by its closure. Transport itself keeps its existing
/// Handler type and lifetime; this is not a second HTTP owner or dispatcher.
#[derive(Clone)]
pub struct HttpImplementation {handler:Handler,execution:ExecutionContract}
impl HttpImplementation {
    pub fn new(handler:Handler,execution:ExecutionContract)->Self {Self {handler,execution}}
    pub fn handler(&self)->Handler {self.handler.clone()}
    pub fn execution_contract(&self)->ExecutionContract {self.execution}
}
#[derive(Clone)]
pub enum Implementation {
    LoadBalance(crate::discovery::policy::LoadBalance),
    /// Explicit implementation evidence for a pure native routing function.
    NativeLoadBalance(crate::discovery::policy::LoadBalance),
    Forward(Arc<dyn Forward>),
    BatchForward(Arc<dyn crate::support::batching::BatchBackend>),
    Cancel(Arc<dyn Cancel>),
    Http(HttpImplementation),
    Transform(Arc<dyn Transform>),
}
impl Implementation {
    pub fn execution_contract(&self)->ExecutionContract {
        match self {
            Self::Forward(value)=>value.execution_contract(),
            Self::BatchForward(_)=>ExecutionContract::NATIVE,
            Self::Cancel(value)=>value.execution_contract(),
            Self::Http(value)=>value.execution_contract(),
            Self::Transform(value)=>value.execution_contract(),
            Self::LoadBalance(_)=>ExecutionContract::UNVERIFIED,
            Self::NativeLoadBalance(_)=>ExecutionContract::NATIVE,
        }
    }
    pub fn kind(&self) -> &'static str {
        match self { Self::LoadBalance(_) | Self::NativeLoadBalance(_) => "load_balance", Self::Forward(_) => "forward", Self::BatchForward(_) => "batch_forward", Self::Cancel(_) => "cancel", Self::Http(_) => "http", Self::Transform(_) => "transform" }
    }
}
/// The same origin service used by default ingress, exposed without PyO3 types.
/// `call` owns startup, results, timeout and physical drain. Cancelling the
/// observer must signal the supplied token and await completion, not drop IO.
pub trait GraphClient: Send + Sync + 'static {
    /// An explicit view of the original owner, with immutable native execution
    /// bindings. Unsupported clients must fail before admission or IO.
    fn native_snapshot(&self) -> Result<Arc<dyn GraphClient>> {
        Err(Error::Protocol("graph client cannot export native execution bindings".into()))
    }
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::UNVERIFIED}
    fn call(&self, request: GraphRequest, consumer: Arc<dyn crate::roles::graph_call::ResultBinding>) -> OriginFuture<()>;
    fn cancel(&self, spec: crate::roles::cancel_coordinator::CancelSpec) -> OriginFuture<crate::roles::cancellation::CancelReceipt>;
}
/// Native-only ingress asks the actual graph owner for a capability view;
/// ordinary Rust graph owners remain free to bridge declared Python business.
pub fn native_graph_client(client: Arc<dyn GraphClient>) -> Result<Arc<dyn GraphClient>> {
    if client.execution_contract().require_native_framework("graph client", true).is_ok() { return Ok(client); }
    let native = client.native_snapshot()?;
    native.execution_contract().require_native_framework("native graph export", true).map_err(Error::Protocol)?;
    Ok(native)
}
pub struct GraphRequest {
    pub request: crate::protocol::RequestKey,
    pub inputs: Fields,
    pub metadata: Fields,
    pub cancel_pre_call: bool,
    pub timeout: Option<Duration>,
    pub cancellation: tokio_util::sync::CancellationToken,
}
#[derive(Clone, Default)]
pub struct Context {
    pub discovery: Option<crate::discovery::ServiceRegistry>,
    pub compiled_graphs: HashMap<String, Arc<crate::graph::compiler::CompiledGraph>>,
    /// The original role media ledger, shared with terminal cleanup.
    pub media: Option<Arc<crate::roles::media_scopes::MediaScopes>>,
    pub forward: Option<Arc<omni_native_runtime::service_abi::NativeService>>,
    pub graphs: HashMap<String, Arc<dyn GraphClient>>,
    /// Retains the existing MM owner through the versioned service ABI.
    pub memory: Option<omni_flow_data_flow_v2::sdk::bridge::ClientBridge>,
    /// Native result materialization retains the existing MM service owner.
    pub output: Option<omni_flow_data_flow_v2::sdk::output::OutputBridge>,
    pub observations: Option<Arc<dyn crate::observability::http::Broadcast>>,
}
pub type Factory = Arc<dyn Fn(Value) -> Result<Implementation> + Send + Sync>;
pub type ContextFactory = Arc<dyn Fn(Value, Context) -> Result<Implementation> + Send + Sync>;
#[derive(Default)]
pub struct Registry { factories: RwLock<HashMap<String, ContextFactory>> }
impl Registry {
    pub fn register(&self, name: &str, factory: Factory) -> Result<()> {
        self.register_with_context(name, Arc::new(move |config, _| factory(config)))
    }
    pub fn register_with_context(&self, name: &str, factory: ContextFactory) -> Result<()> {
        crate::nonempty(name, "Rust implementation name")?;
        let mut factories = self.factories.write().unwrap();
        if factories.contains_key(name) { return Err(Error::Protocol(format!("Rust implementation {name:?} already registered"))); }
        factories.insert(name.into(), factory);
        Ok(())
    }
    pub fn resolve(&self, name: &str, config: Value) -> Result<Implementation> {
        self.resolve_with_context(name, config, Context::default())
    }
    pub fn resolve_with_context(&self, name: &str, config: Value, context: Context) -> Result<Implementation> {
        let factory = self.factories.read().unwrap().get(name).cloned()
            .ok_or_else(|| Error::Protocol(format!("Rust implementation {name:?} is not linked/registered")))?;
        // A constructor can resolve dependencies or register other factories.
        // No user code executes under the registry lock.
        factory(config, context)
    }
}
pub fn linked_registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let registry=Registry::default();
        native_forward::register(&registry).expect("unique native forward implementation");
        crate::discovery::policy::register(&registry).expect("unique load balance implementations");
        crate::observability::resources::register(&registry).expect("unique resource monitor implementations");
        crate::observability::http::register(&registry).expect("unique builtin Rust implementation names");
        registry
    })
}

/// Custom business Futures poll on the existing interface workers. Explicitly
/// nonblocking framework adapters poll on system workers while retaining the
/// capability to dispatch business computation. Pending IO occupies neither
/// worker. Admission/finalization retain their original owner outside this wrapper.
pub struct DomainForward {
    pub forward: Arc<dyn Forward>,
    pub domain: omni_native_runtime::execution_domain::ExecutionDomain,
}
struct DomainInvocationFuture {
    inner: ForwardFuture,
    invocation: Arc<ForwardInvocation>,
    probe: Option<crate::observability::probes::ProbeContext>,
    domain: Option<omni_native_runtime::execution_domain::ExecutionDomain>,
}
impl std::future::Future for DomainInvocationFuture {
    type Output=Result<()>;
    fn poll(mut self:std::pin::Pin<&mut Self>,cx:&mut std::task::Context<'_>)->std::task::Poll<Self::Output> {
        let _invocation=crate::execution::invocation::enter_shared(self.invocation.clone());
        let _probe=crate::observability::probes::enter(self.probe.clone());
        let _domain = self
            .domain
            .as_ref()
            .map(|domain| omni_native_runtime::execution_domain::ExecutionDomain::enter(Some(domain.clone())));
        self.inner.as_mut().poll(cx)
    }
}
impl Forward for DomainForward {
    fn execution_contract(&self)->ExecutionContract {self.forward.execution_contract()}
    fn nonblocking_start(&self)->bool {true}
    fn emits_single_frame(&self) -> bool { self.forward.emits_single_frame() }
    fn start(&self,input:crate::runtime::models::ActivationPayload,
        invocation:&crate::execution::invocation::ForwardInvocation,
        _emit:&mut(dyn FnMut(crate::runtime::models::Fields)->Result<()>+Send),
        emit_async:crate::execution::registry::AsyncEmit)->Result<crate::execution::registry::ForwardFuture> {
        let emit_batch: crate::execution::registry::AsyncEmitBatch = {
            let emit_async = emit_async.clone();
            Arc::new(move |frames| {
                let emit_async = emit_async.clone();
                Box::pin(async move {
                    for fields in frames {
                        emit_async(fields).await?;
                    }
                    Ok(())
                })
            })
        };
        self.start_with_batch(input, invocation, _emit, emit_async, emit_batch)
    }
    fn start_with_batch(
        &self,
        input: crate::runtime::models::ActivationPayload,
        invocation: &crate::execution::invocation::ForwardInvocation,
        _emit: &mut (dyn FnMut(crate::runtime::models::Fields) -> Result<()> + Send),
        emit_async: crate::execution::registry::AsyncEmit,
        emit_batch: crate::execution::registry::AsyncEmitBatch,
    ) -> Result<crate::execution::registry::ForwardFuture> {
        let forward=self.forward.clone();let invocation=Arc::new(invocation.clone());
        let probe=crate::observability::probes::current_context();
        let nonblocking = self.forward.nonblocking_future();
        let domain = self.domain.clone().with_nonblocking_poll(nonblocking);
        if nonblocking {
            let _scope = omni_native_runtime::execution_domain::ExecutionDomain::enter(Some(domain.clone()));
            let mut emit = |fields| {
                let _system = omni_native_runtime::execution_domain::ExecutionDomain::enter(None);
                crate::support::task::block_on(emit_async(fields))
            };
            let inner = forward.start_with_batch(
                input,
                &invocation,
                &mut emit,
                emit_async.clone(),
                emit_batch,
            )?;
            return Ok(Box::pin(DomainInvocationFuture {
                inner,
                invocation,
                probe,
                domain: Some(domain),
            }));
        }
        let _scope=omni_native_runtime::execution_domain::ExecutionDomain::enter(Some(domain));
        let business_invocation=invocation.clone();
        let business=Box::pin(async move {
            let mut emit=|fields| {
                let _system=omni_native_runtime::execution_domain::ExecutionDomain::enter(None);
                crate::support::task::block_on(emit_async(fields))
            };
            forward
                .start_with_batch(input, &business_invocation, &mut emit, emit_async.clone(), emit_batch)?
                .await
        });
        let pending=omni_native_runtime::task::submit_in_domain(DomainInvocationFuture {inner:business,invocation,probe,domain:None})
            .map_err(|error|Error::Runtime(error.into()))?;
        Ok(Box::pin(async move {pending.await.ok_or_else(||Error::Runtime("interface business future stopped".into()))?}))
    }
    fn supports_activation_batch(&self) -> bool {
        self.forward.supports_activation_batch()
    }
    fn start_activation_batch(
        &self,
        inputs: Vec<crate::runtime::models::ActivationPayload>,
        invocation: &crate::execution::invocation::ForwardInvocation,
        emit_indexed: crate::execution::registry::AsyncEmitIndexedBatch,
    ) -> Result<crate::execution::registry::ForwardFuture> {
        let forward = self.forward.clone();
        let invocation = Arc::new(invocation.clone());
        let probe = crate::observability::probes::current_context();
        let nonblocking = self.forward.nonblocking_future();
        let domain = self.domain.clone().with_nonblocking_poll(nonblocking);
        if nonblocking {
            let _scope = omni_native_runtime::execution_domain::ExecutionDomain::enter(Some(domain.clone()));
            let inner = forward.start_activation_batch(inputs, &invocation, emit_indexed)?;
            return Ok(Box::pin(DomainInvocationFuture {
                inner,
                invocation,
                probe,
                domain: Some(domain),
            }));
        }
        let _scope = omni_native_runtime::execution_domain::ExecutionDomain::enter(Some(domain));
        let business_invocation = invocation.clone();
        let business = Box::pin(async move {
            forward
                .start_activation_batch(inputs, &business_invocation, emit_indexed)?
                .await
        });
        let pending = omni_native_runtime::task::submit_in_domain(DomainInvocationFuture {
            inner: business,
            invocation,
            probe,
            domain: None,
        })
        .map_err(|error| Error::Runtime(error.into()))?;
        Ok(Box::pin(async move {
            pending
                .await
                .ok_or_else(|| Error::Runtime("interface business future stopped".into()))?
        }))
    }
}

/// Membership spans both synchronous execution and an asynchronous stream.
/// All emissions still use the engine's original physical-ACK boundary.
pub type BusinessDispatch = Arc<dyn Fn(Box<dyn FnOnce() + Send>) -> Result<()> + Send + Sync>;
pub struct RoleForward {
    forward: Arc<dyn Forward>,
    active: ActiveCancelInterfaces,
    interface: String,
    has_cancel: bool,
    dispatch: BusinessDispatch,
    fence: Arc<dyn Fn(&crate::protocol::RequestKey) + Send + Sync>,
    callbacks_contract: ExecutionContract,
}
impl RoleForward {
    /// Arbitrary callback closures carry no native execution evidence.
    pub fn with_callbacks(forward: Arc<dyn Forward>, active: ActiveCancelInterfaces,
        interface: String, has_cancel: bool, dispatch: BusinessDispatch,
        fence: Arc<dyn Fn(&crate::protocol::RequestKey) + Send + Sync>) -> Self {
        Self { forward, active, interface, has_cancel, dispatch, fence,
            callbacks_contract: ExecutionContract::UNVERIFIED }
    }
    /// Capture only the original engine's native worker admission and control
    /// signal. Its lifecycle effects are accounted by that engine's binding
    /// contract, avoiding a recursive engine→forward→engine contract walk.
    pub fn for_engine(forward: Arc<dyn Forward>, active: ActiveCancelInterfaces,
        interface: String, has_cancel: bool, engine: &crate::execution::ControlFlowEngine) -> Self {
        let weak = engine.downgrade();
        let business = weak.clone();
        Self { forward, active, interface, has_cancel,
            dispatch: Arc::new(move |job| business.upgrade()
                .ok_or_else(|| Error::Runtime("forward engine closed".into()))?.submit_forward_start(job)),
            fence: Arc::new(move |request| {
                if let Some(engine) = weak.upgrade() { engine.cancel_gc(request, "cancelled before interface start"); }
            }),
            callbacks_contract: ExecutionContract::NATIVE }
    }
}
struct Membership { active: ActiveCancelInterfaces, request: crate::protocol::RequestKey, interface: String, token: Option<u64> }
impl Drop for Membership { fn drop(&mut self) { self.active.leave(&self.request, &self.interface, self.token); } }
impl Forward for RoleForward {
    fn execution_contract(&self) -> ExecutionContract {
        self.forward.execution_contract().union(self.active.execution_contract()).union(self.callbacks_contract)
    }
    fn nonblocking_start(&self)->bool {true}
    fn emits_single_frame(&self) -> bool { self.forward.emits_single_frame() }
    fn start(&self, input: ActivationPayload, invocation: &ForwardInvocation,
        _emit: &mut (dyn FnMut(Fields) -> Result<()> + Send), emit_async: AsyncEmit) -> Result<ForwardFuture> {
        let emit_batch: crate::execution::registry::AsyncEmitBatch = {
            let emit_async = emit_async.clone();
            Arc::new(move |frames| {
                let emit_async = emit_async.clone();
                Box::pin(async move {
                    for fields in frames {
                        emit_async(fields).await?;
                    }
                    Ok(())
                })
            })
        };
        self.start_with_batch(input, invocation, _emit, emit_async, emit_batch)
    }
    fn start_with_batch(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        _emit: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit_async: AsyncEmit,
        emit_batch: crate::execution::registry::AsyncEmitBatch,
    ) -> Result<ForwardFuture> {
        let active=self.active.clone();let interface=self.interface.clone();let has_cancel=self.has_cancel;
        let invocation=invocation.clone();let forward=self.forward.clone();let fence=self.fence.clone();let dispatch=self.dispatch.clone();let nonblocking=forward.nonblocking_start();
        Ok(Box::pin(async move {
            let diagnostic=crate::observability::first_output::FirstOutput::new(&interface,&invocation.request);
            let admitted=active.enter_async(&invocation.request,&interface,has_cancel,
                CancelInterfaceMember {node_key:invocation.node_key.clone(),activation_id:invocation.activation_id.clone(),
                    dp_idx:invocation.user_meta.get("dp_room").and_then(Value::as_i64)},invocation.cancellation.is_cancelled()).await?;
            diagnostic.mark("cancel_admitted");
            let _guard=Membership {active,request:invocation.request.clone(),interface,token:admitted.token};
            if let Some(error)=admitted.control_error {return Err(Error::Runtime(error));}
            if admitted.cancelled || invocation.cancellation.is_cancelled() {
                invocation.cancellation.cancel();fence(&invocation.request);return Err(Error::Settled);
            }
            // Query admission is complete before the existing shared business
            // worker runs start. Preserve synchronous emission and computation
            // contracts without moving either onto the query thread/IO loop.
            let diag_active = diagnostic.is_active();
            let emit_async: AsyncEmit = if diag_active {
                let trace = diagnostic.clone();
                let original_emit = emit_async;
                Arc::new(move |fields| {
                    let first = trace.first();
                    if first {
                        trace.mark("first_emit");
                    }
                    let future = original_emit(fields);
                    let trace = trace.clone();
                    Box::pin(async move {
                        let result = future.await;
                        if first {
                            trace.mark("first_emit_acked");
                        }
                        result
                    })
                })
            } else {
                emit_async
            };
            let emit_batch: crate::execution::registry::AsyncEmitBatch = if diag_active {
                let batch_trace = diagnostic.clone();
                let original_batch = emit_batch;
                Arc::new(move |frames| {
                    let first = batch_trace.first();
                    if first {
                        batch_trace.mark("first_emit");
                    }
                    let future = original_batch(frames);
                    let batch_trace = batch_trace.clone();
                    Box::pin(async move {
                        let result = future.await;
                        if first {
                            batch_trace.mark("first_emit_acked");
                        }
                        result
                    })
                })
            } else {
                emit_batch
            };
            diagnostic.mark("business_start");
            if nonblocking {
                if invocation.cancellation.is_cancelled() {
                    return Err(Error::Settled);
                }
                let mut emit = |fields| crate::support::task::block_on(emit_async(fields));
                let future = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    forward.start_with_batch(
                        input,
                        &invocation,
                        &mut emit,
                        emit_async.clone(),
                        emit_batch.clone(),
                    )
                }))
                .unwrap_or_else(|_| Err(Error::Runtime("Rust forward start panicked".into())))?;
                future.await
            } else {
                let (ready, done) = crate::support::promise::promise();
                let start = move || {
                    if invocation.cancellation.is_cancelled() {
                        ready.resolve(Err(Error::Settled));
                        return;
                    }
                    let mut emit = |fields| crate::support::task::block_on(emit_async(fields));
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        forward.start_with_batch(
                            input,
                            &invocation,
                            &mut emit,
                            emit_async.clone(),
                            emit_batch.clone(),
                        )
                    }))
                    .unwrap_or_else(|_| Err(Error::Runtime("Rust forward start panicked".into())));
                    ready.resolve(result);
                };
                // Use the engine's existing business pool. A synchronous forward
                // must never consume a native Future worker needed by cancellation.
                dispatch(Box::new(start))?;
                done.await
                    .ok_or_else(|| Error::Runtime("Rust forward worker stopped".into()))??
                    .await
            }
        }))
    }
    fn supports_activation_batch(&self) -> bool {
        self.forward.supports_activation_batch()
    }
    fn start_activation_batch(
        &self,
        inputs: Vec<ActivationPayload>,
        invocation: &ForwardInvocation,
        emit_indexed: crate::execution::registry::AsyncEmitIndexedBatch,
    ) -> Result<ForwardFuture> {
        let active = self.active.clone();
        let interface = self.interface.clone();
        let has_cancel = self.has_cancel;
        let invocation = invocation.clone();
        let forward = self.forward.clone();
        let fence = self.fence.clone();
        let dispatch = self.dispatch.clone();
        let nonblocking = forward.nonblocking_start();
        Ok(Box::pin(async move {
            let diagnostic =
                crate::observability::first_output::FirstOutput::new(&interface, &invocation.request);
            let admitted = active
                .enter_async(
                    &invocation.request,
                    &interface,
                    has_cancel,
                    CancelInterfaceMember {
                        node_key: invocation.node_key.clone(),
                        activation_id: invocation.activation_id.clone(),
                        dp_idx: invocation.user_meta.get("dp_room").and_then(Value::as_i64),
                    },
                    invocation.cancellation.is_cancelled(),
                )
                .await?;
            diagnostic.mark("cancel_admitted");
            let _guard = Membership {
                active,
                request: invocation.request.clone(),
                interface,
                token: admitted.token,
            };
            if let Some(error) = admitted.control_error {
                return Err(Error::Runtime(error));
            }
            if admitted.cancelled || invocation.cancellation.is_cancelled() {
                invocation.cancellation.cancel();
                fence(&invocation.request);
                return Err(Error::Settled);
            }
            let emit_indexed: crate::execution::registry::AsyncEmitIndexedBatch =
                if diagnostic.is_active() {
                    let trace = diagnostic.clone();
                    let original_emit = emit_indexed;
                    Arc::new(move |items| {
                        let first = trace.first();
                        if first {
                            trace.mark("first_emit");
                        }
                        let future = original_emit(items);
                        let trace = trace.clone();
                        Box::pin(async move {
                            let result = future.await;
                            if first {
                                trace.mark("first_emit_acked");
                            }
                            result
                        })
                    })
                } else {
                    emit_indexed
                };
            diagnostic.mark("business_start");
            if nonblocking {
                if invocation.cancellation.is_cancelled() {
                    return Err(Error::Settled);
                }
                let future = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    forward.start_activation_batch(inputs, &invocation, emit_indexed)
                }))
                .unwrap_or_else(|_| {
                    Err(Error::Runtime("Rust forward batch start panicked".into()))
                })?;
                future.await
            } else {
                let (ready, done) = crate::support::promise::promise();
                let start = move || {
                    if invocation.cancellation.is_cancelled() {
                        ready.resolve(Err(Error::Settled));
                        return;
                    }
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        forward.start_activation_batch(inputs, &invocation, emit_indexed)
                    }))
                    .unwrap_or_else(|_| {
                        Err(Error::Runtime("Rust forward batch start panicked".into()))
                    });
                    ready.resolve(result);
                };
                dispatch(Box::new(start))?;
                done.await
                    .ok_or_else(|| Error::Runtime("Rust forward worker stopped".into()))??
                    .await
            }
        }))
    }
}

/// A Rust observer has the same detached-owner contract as the Python SDK.
/// Dropping it signals a child token; it cannot cancel a sibling or abandon
/// accepted work while cleanup is still using request resources.
pub(crate) fn owned_call<T: Send + 'static>(parent: tokio_util::sync::CancellationToken,
    operation: impl FnOnce(tokio_util::sync::CancellationToken) -> OriginFuture<T> + Send + 'static) -> OriginFuture<T> {
    owned_call_with_domain(parent, operation, None)
}
/// A forward's detached owner retains its interface capability. Ordinary graph
/// clients and cancellation owners deliberately remain in the system domain.
pub(crate) fn owned_call_in_domain<T: Send + 'static>(parent: tokio_util::sync::CancellationToken,
    operation: impl FnOnce(tokio_util::sync::CancellationToken) -> OriginFuture<T> + Send + 'static) -> OriginFuture<T> {
    owned_call_with_domain(parent, operation, omni_native_runtime::execution_domain::ExecutionDomain::current())
}
fn owned_call_with_domain<T: Send + 'static>(parent: tokio_util::sync::CancellationToken,
    operation: impl FnOnce(tokio_util::sync::CancellationToken) -> OriginFuture<T> + Send + 'static,
    domain: Option<omni_native_runtime::execution_domain::ExecutionDomain>) -> OriginFuture<T> {
    let cancellation = parent.child_token();
    let token = cancellation.clone();
    let (done, ready) = crate::support::promise::promise();
    let _scope = omni_native_runtime::execution_domain::ExecutionDomain::enter(domain);
    let _ = crate::support::task::Task::try_spawn_in_domain(async move {
        let result = crate::support::task::catch_result(async move { operation(token).await }, "Rust graph client panicked").await;
        done.resolve(result);
    });
    struct Observer(Option<tokio_util::sync::CancellationToken>);
    impl Drop for Observer { fn drop(&mut self) { if let Some(token) = self.0.take() { token.cancel(); } } }
    let guard = Observer(Some(cancellation));
    Box::pin(async move {
        let mut guard = guard;
        let result = ready.await.ok_or_else(|| Error::Runtime("Rust graph owner stopped".into()))?;
        guard.0.take(); result
    })
}

/// Native hooks share flights between native coordinator and Python override
/// callers. A timeout requests cancellation AND joins the physical body.
#[derive(Clone)]
pub struct CancelBinding { pub callback: Arc<dyn Cancel>, pub flights: CancelHookFlights }
impl CancelBinding {
    pub fn new(callback: Arc<dyn Cancel>) -> Self { Self { callback, flights: Default::default() } }
    pub fn invoke(&self, context: InterfaceCancelContext, timeout: Duration) -> OriginFuture<HookResult> {
        let key = HookKey { request: context.request.clone(), cancel_id: context.cancel_id.clone(), interface_name: context.interface_name.clone() };
        let admission = self.flights.begin(key.clone(), true);
        if admission.owner {
            let callback = self.callback.clone(); let flights = self.flights.clone();
            crate::support::task::Task::spawn_background(async move {
                let token = CancellationToken::default();
                let body_token = token.clone();
                let body = crate::support::task::catch_result(async move { callback.cancel(context, body_token).await }, "Rust cancel hook panicked"); tokio::pin!(body);
                let result = tokio::select! { biased;
                    result = &mut body => match result { Ok(()) => HookResult { outcome: HookOutcome::Succeeded, detail: String::new() }, Err(error) => HookResult { outcome: HookOutcome::Failed, detail: error.to_string() } },
                    elapsed = omni_native_runtime::io::deadline_future(timeout) => {
                        token.cancel(); let cleanup = body.await;
                        if let Err(error) = elapsed {
                            HookResult { outcome: HookOutcome::Failed, detail: format!("cancel deadline unavailable: {error}; cleanup: {cleanup:?}") }
                        } else { HookResult { outcome: HookOutcome::TimedOut, detail: match cleanup { Ok(()) | Err(Error::Settled) => format!("cancel hook timed out after {}s", timeout.as_secs_f64()), Err(error) => format!("cancel hook timed out; cleanup failed: {error}") } } }
                    }
                };
                flights.finish(&key, result);
            });
        }
        Box::pin(async move { admission.result.await.ok_or_else(|| Error::Runtime("native cancel hook flight discarded".into())) })
    }
}

#[cfg(test)]
#[path = "extensions_tests.rs"]
mod tests;
